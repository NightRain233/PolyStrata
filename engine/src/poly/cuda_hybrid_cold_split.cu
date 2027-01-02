// src/poly/cuda_hybrid_cold_split.cu - Graph-capturable CUDA kernels for hybrid CPU + GPU-PCIe
// parallel cold-expert split during partial-VRAM MoE decode & batch verification.
//
// Zero local/stack spills (all per-layer planning buffers live in shared memory).
// Every non-pruned routed pick is guaranteed computed exactly once: either on GPU via `d_tab`
// (VRAM cached or PCIe-staged into `stage_`) or on CPU via `ExpertBell`, never both and never dropped.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_hybrid_cold_split.hpp"
#include "bell.cuh"
#include "bell_limits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

__device__ __forceinline__ float hc_raw_prob(const float* __restrict__ escale, int32_t e, float wk) {
    if (escale != nullptr && e >= 0) {
        const float s = escale[e];
        return (s != 0.0f && isfinite(s)) ? (wk / s) : 0.0f;
    }
    return wk;
}

__device__ __forceinline__ float hc_renorm_scale(bool pruned, float wo, float wk) {
    if (pruned && isfinite(wo) && isfinite(wk) && wo > 0.0f && wk > 0.0f) {
        const float denom = fmaxf(wk, 6.103515625e-5f * wo);
        const float ratio = wo / denom;
        if (isfinite(ratio) && ratio > 0.0f) return ratio;
    }
    return 1.0f;
}

__device__ __forceinline__ void hc_poke_release_sys(volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    bell_poke(p, v);
    __threadfence_system();
#endif
}

__device__ __forceinline__ void hc_copy_x_to_hx_f4(float* hx, const float* x, int total) {
    if (total <= 0) return;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hx) & 15u) == 0u) &&
        ((total & 3) == 0)) {
        const int n4 = total >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ hx4 = reinterpret_cast<float4*>(hx);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) hx4[i] = x4[i];
    } else {
        for (int i = threadIdx.x; i < total; i += blockDim.x) hx[i] = x[i];
    }
}

__device__ __forceinline__ uint4 hc_ld_cv_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return __ldcv(p);
#endif
}

__device__ __forceinline__ void hc_copy_pcie_streaming(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                                       size_t bytes) {
    if (bytes == 0u) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);

    if ((align_mask & 15u) == 0u) {
        const size_t n16 = bytes >> 4;
        const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d16 = reinterpret_cast<uint4*>(dst);
        for (size_t k = tid; k < n16; k += stride) {
            d16[k] = hc_ld_cv_u4(s16 + k);
        }
        const size_t tail_off = n16 << 4;
        for (size_t b = tail_off + tid; b < bytes; b += stride) {
            dst[b] = __ldcv(src + b);
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n4 = bytes >> 2;
        const uint32_t* __restrict__ s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* __restrict__ d4 = reinterpret_cast<uint32_t*>(dst);
        for (size_t k = tid; k < n4; k += stride) {
            d4[k] = __ldcv(s4 + k);
        }
        const size_t tail_off = n4 << 2;
        for (size_t b = tail_off + tid; b < bytes; b += stride) {
            dst[b] = __ldcv(src + b);
        }
    } else {
        for (size_t b = tid; b < bytes; b += stride) {
            dst[b] = __ldcv(src + b);
        }
    }
}

__global__ void __launch_bounds__(256)
hybrid_bell_plan_and_ring_kernel(const void* const* __restrict__ slots, const void* const* __restrict__ far_gu,
                                 const void* const* __restrict__ far_d, const void* zero_slot,
                                 const int32_t* __restrict__ ids, float* __restrict__ w, int n_expert, int n_used,
                                 int skip_from, int layer, const float* __restrict__ x, float* hx, int n_embd,
                                 int rows, uint8_t* stage, size_t stage_stride, int max_gpu_stage,
                                 void** __restrict__ d_tab, HybridColdFetch* __restrict__ d_fetch,
                                 int* __restrict__ d_nfetch, ExpertBell* bell, uint32_t* __restrict__ seq,
                                 HybridColdCostModel cost, bool tail_renorm, const float* __restrict__ escale) {
    __shared__ int s_cpu_jobs;
    __shared__ int32_t e_all[kBellJobs];
    __shared__ int32_t r_all[kBellJobs];
    __shared__ float w_all[kBellJobs];
    __shared__ uint8_t pick_uniq[kBellJobs];
    __shared__ int32_t pruned_e[kBellJobs];
    __shared__ int32_t uniq_e[kBellJobs];
    __shared__ uint8_t uniq_cnt[kBellJobs];
    __shared__ uint8_t uniq_elig[kBellJobs];
    __shared__ uint8_t uniq_to_gpu[kBellJobs];

    // Step 1: Initialize d_tab[0..n_expert-1] to VRAM slot or zero_slot in parallel.
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const void* const s = slots[e];
        d_tab[e] = const_cast<void*>(s != nullptr ? s : zero_slot);
    }
    __syncthreads();

    // Step 2: Thread 0 scans routed misses, applies exact tail_skip/tail_renorm parity,
    // partitions distinct cold misses between GPU-PCIe and CPU doorbell.
    if (threadIdx.x == 0) {
        if (bell_peek(&bell->abort)) {
            s_cpu_jobs = 0;
            *d_nfetch = 0;
            seq[1] = 0u;
        } else {
            int total_m = 0;
            int n_pruned = 0;
            for (int t = 0; t < rows; ++t) {
                const int m0 = total_m;
                float w_orig = 0.0f;
                float w_kept = 0.0f;
                bool pruned = false;
                for (int u = 0; u < n_used; ++u) {
                    const int k = t * n_used + u;
                    const int32_t e = ids[k];
                    if (e < 0 || e >= n_expert) continue;
                    const float wk = w[k];
                    const float rk = tail_renorm ? hc_raw_prob(escale, e, wk) : 0.0f;
                    if (tail_renorm) w_orig += rk;
                    if (slots[e] != nullptr) {
                        if (tail_renorm) w_kept += rk;
                    } else if (u < skip_from) {
                        if (total_m < kBellJobs) {
                            if (tail_renorm) w_kept += rk;
                            e_all[total_m] = e;
                            r_all[total_m] = t;
                            w_all[total_m] = wk;
                            ++total_m;
                        }
                    } else {
                        pruned = true;
                        if (n_pruned < kBellJobs) pruned_e[n_pruned++] = e;
                    }
                }
                if (tail_renorm) {
                    const float sc = hc_renorm_scale(pruned, w_orig, w_kept);
                    if (sc != 1.0f) {
                        for (int u = 0; u < n_used; ++u) {
                            const int k = t * n_used + u;
                            const int32_t e = ids[k];
                            if (e >= 0 && e < n_expert && (slots[e] != nullptr || u < skip_from)) {
                                w[k] *= sc;
                            }
                        }
                        for (int i = m0; i < total_m; ++i) w_all[i] *= sc;
                    }
                }
            }

            // Aggregate distinct cold experts and per-expert multiplicity.
            int n_uniq = 0;
            for (int i = 0; i < total_m; ++i) {
                const int32_t e = e_all[i];
                int found = -1;
                for (int d = 0; d < n_uniq; ++d) {
                    if (uniq_e[d] == e) {
                        found = d;
                        break;
                    }
                }
                if (found < 0) {
                    found = n_uniq++;
                    uniq_e[found] = e;
                    uniq_cnt[found] = 1u;
                    bool was_pruned = false;
                    for (int p = 0; p < n_pruned; ++p) {
                        if (pruned_e[p] == e) {
                            was_pruned = true;
                            break;
                        }
                    }
                    const bool mapped = (far_gu != nullptr && far_d != nullptr &&
                                         far_gu[e] != nullptr && far_d[e] != nullptr);
                    uniq_elig[found] = (mapped && !was_pruned) ? 1u : 0u;
                } else if (uniq_cnt[found] < 255u) {
                    ++uniq_cnt[found];
                }
                pick_uniq[i] = static_cast<uint8_t>(found);
            }

            const int cap = max_gpu_stage < kHybridColdMaxStage ? max_gpu_stage : kHybridColdMaxStage;
            (void) hybrid_cold_assign(uniq_e, uniq_cnt, uniq_elig, n_uniq, rows, cap, cost, uniq_to_gpu);

            int n_fetch = 0;
            for (int d = 0; d < n_uniq; ++d) {
                if (uniq_to_gpu[d] == 0u) continue;
                const int32_t e = uniq_e[d];
                void* const dst = stage + static_cast<size_t>(n_fetch) * stage_stride;
                d_tab[e] = dst;
                d_fetch[n_fetch].gu_src = far_gu[e];
                d_fetch[n_fetch].d_src = far_d[e];
                d_fetch[n_fetch].dst = dst;
                ++n_fetch;
            }
            *d_nfetch = n_fetch;

            int j = 0;
            for (int i = 0; i < total_m; ++i) {
                if (uniq_to_gpu[pick_uniq[i]] != 0u) continue;
                bell->e[j] = e_all[i];
                bell->row[j] = r_all[i];
                bell->w[j] = w_all[i];
                ++j;
            }
            s_cpu_jobs = j;
            if (j > 0) {
                bell->layer = layer;
                bell->n = j;
                bell->rows = rows;
            }
        }
    }
    __syncthreads();

    if (s_cpu_jobs == 0) {
        if (threadIdx.x == 0) seq[1] = 0u;
        return;
    }

    hc_copy_x_to_hx_f4(hx, x, rows * n_embd);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = ++seq[0];
        if (s == 0u) s = ++seq[0];
        hc_poke_release_sys(&bell->ring, s);
        seq[1] = s;
    }
}

constexpr int kHybridDualMaxJobs = 2 * kBellJobs;

__global__ void __launch_bounds__(256)
hybrid_bell_plan_and_ring_dual_kernel(const void* const* __restrict__ slots, const void* const* __restrict__ far_gu,
                                      const void* const* __restrict__ far_d, const void* zero_slot,
                                      const int32_t* __restrict__ ids, float* __restrict__ w, int n_expert, int n_used,
                                      int skip_from, int layer, const float* __restrict__ x, float* hx, int n_embd,
                                      int rows, int split_row, uint8_t* stage, size_t stage_stride, int max_gpu_stage,
                                      void** __restrict__ d_tab, HybridColdFetch* __restrict__ d_fetch,
                                      int* __restrict__ d_nfetch, ExpertBell* bell1, uint32_t* __restrict__ seq1,
                                      ExpertBell* bell2, uint32_t* __restrict__ seq2, HybridColdCostModel cost,
                                      bool tail_renorm, const float* __restrict__ escale) {
    __shared__ int s_j1;
    __shared__ int s_j2;
    __shared__ int s_unified;
    __shared__ int32_t e_all[kHybridDualMaxJobs];
    __shared__ int32_t r_all[kHybridDualMaxJobs];
    __shared__ float w_all[kHybridDualMaxJobs];
    __shared__ uint16_t pick_uniq[kHybridDualMaxJobs];
    __shared__ int32_t pruned_e[kHybridDualMaxJobs];
    __shared__ int32_t uniq_e[kHybridDualMaxJobs];
    __shared__ uint8_t uniq_cnt[kHybridDualMaxJobs];
    __shared__ uint8_t uniq_elig[kHybridDualMaxJobs];
    __shared__ uint8_t uniq_to_gpu[kHybridDualMaxJobs];

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const void* const s = slots[e];
        d_tab[e] = const_cast<void*>(s != nullptr ? s : zero_slot);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (bell_peek(&bell1->abort) || bell_peek(&bell2->abort)) {
            s_j1 = 0;
            s_j2 = 0;
            s_unified = 0;
            *d_nfetch = 0;
            seq1[1] = 0u;
            seq1[2] = 0u;
            seq2[1] = 0u;
        } else {
            int total_m = 0;
            int n_pruned = 0;
            for (int t = 0; t < rows; ++t) {
                const int m0 = total_m;
                float w_orig = 0.0f;
                float w_kept = 0.0f;
                bool pruned = false;
                for (int u = 0; u < n_used; ++u) {
                    const int k = t * n_used + u;
                    const int32_t e = ids[k];
                    if (e < 0 || e >= n_expert) continue;
                    const float wk = w[k];
                    const float rk = tail_renorm ? hc_raw_prob(escale, e, wk) : 0.0f;
                    if (tail_renorm) w_orig += rk;
                    if (slots[e] != nullptr) {
                        if (tail_renorm) w_kept += rk;
                    } else if (u < skip_from) {
                        if (total_m < kHybridDualMaxJobs) {
                            if (tail_renorm) w_kept += rk;
                            e_all[total_m] = e;
                            r_all[total_m] = t;
                            w_all[total_m] = wk;
                            ++total_m;
                        }
                    } else {
                        pruned = true;
                        if (n_pruned < kHybridDualMaxJobs) pruned_e[n_pruned++] = e;
                    }
                }
                if (tail_renorm) {
                    const float sc = hc_renorm_scale(pruned, w_orig, w_kept);
                    if (sc != 1.0f) {
                        for (int u = 0; u < n_used; ++u) {
                            const int k = t * n_used + u;
                            const int32_t e = ids[k];
                            if (e >= 0 && e < n_expert && (slots[e] != nullptr || u < skip_from)) {
                                w[k] *= sc;
                            }
                        }
                        for (int i = m0; i < total_m; ++i) w_all[i] *= sc;
                    }
                }
            }

            int n_uniq = 0;
            for (int i = 0; i < total_m; ++i) {
                const int32_t e = e_all[i];
                int found = -1;
                for (int d = 0; d < n_uniq; ++d) {
                    if (uniq_e[d] == e) {
                        found = d;
                        break;
                    }
                }
                if (found < 0) {
                    found = n_uniq++;
                    uniq_e[found] = e;
                    uniq_cnt[found] = 1u;
                    bool was_pruned = false;
                    for (int p = 0; p < n_pruned; ++p) {
                        if (pruned_e[p] == e) {
                            was_pruned = true;
                            break;
                        }
                    }
                    const bool mapped = (far_gu != nullptr && far_d != nullptr &&
                                         far_gu[e] != nullptr && far_d[e] != nullptr);
                    uniq_elig[found] = (mapped && !was_pruned) ? 1u : 0u;
                } else if (uniq_cnt[found] < 255u) {
                    ++uniq_cnt[found];
                }
                pick_uniq[i] = static_cast<uint16_t>(found);
            }

            const int cap = max_gpu_stage < kHybridColdMaxStage ? max_gpu_stage : kHybridColdMaxStage;
            (void) hybrid_cold_assign(uniq_e, uniq_cnt, uniq_elig, n_uniq, rows, cap, cost, uniq_to_gpu);

            int n_fetch = 0;
            for (int d = 0; d < n_uniq; ++d) {
                if (uniq_to_gpu[d] == 0u) continue;
                const int32_t e = uniq_e[d];
                void* const dst = stage + static_cast<size_t>(n_fetch) * stage_stride;
                d_tab[e] = dst;
                d_fetch[n_fetch].gu_src = far_gu[e];
                d_fetch[n_fetch].d_src = far_d[e];
                d_fetch[n_fetch].dst = dst;
                ++n_fetch;
            }
            *d_nfetch = n_fetch;

            int total_cpu = 0;
            for (int i = 0; i < total_m; ++i) {
                if (uniq_to_gpu[pick_uniq[i]] == 0u) ++total_cpu;
            }

            if (total_cpu == 0) {
                s_j1 = 0;
                s_j2 = 0;
                s_unified = 0;
            } else if (total_cpu <= kBellJobs) {
                int j = 0;
                for (int i = 0; i < total_m; ++i) {
                    if (uniq_to_gpu[pick_uniq[i]] != 0u) continue;
                    bell1->e[j] = e_all[i];
                    bell1->row[j] = r_all[i];
                    bell1->w[j] = w_all[i];
                    ++j;
                }
                bell1->layer = layer;
                bell1->n = j;
                bell1->rows = rows;
                s_j1 = j;
                s_j2 = 0;
                s_unified = 1;
            } else {
                int j1 = 0;
                int j2 = 0;
                for (int i = 0; i < total_m; ++i) {
                    if (uniq_to_gpu[pick_uniq[i]] != 0u) continue;
                    const int r = r_all[i];
                    if (r < split_row) {
                        if (j1 < kBellJobs) {
                            bell1->e[j1] = e_all[i];
                            bell1->row[j1] = r;
                            bell1->w[j1] = w_all[i];
                            ++j1;
                        }
                    } else {
                        if (j2 < kBellJobs) {
                            bell2->e[j2] = e_all[i];
                            bell2->row[j2] = r - split_row;
                            bell2->w[j2] = w_all[i];
                            ++j2;
                        }
                    }
                }
                if (j1 > 0) {
                    bell1->layer = layer;
                    bell1->n = j1;
                    bell1->rows = split_row;
                }
                if (j2 > 0) {
                    bell2->layer = layer;
                    bell2->n = j2;
                    bell2->rows = rows - split_row;
                }
                s_j1 = j1;
                s_j2 = j2;
                s_unified = 0;
            }
        }
    }
    __syncthreads();

    if (s_j1 == 0 && s_j2 == 0) {
        if (threadIdx.x == 0) {
            seq1[1] = 0u;
            seq1[2] = 0u;
            seq2[1] = 0u;
        }
        return;
    }

    if (s_unified != 0 || (s_j1 > 0 && s_j2 > 0)) {
        hc_copy_x_to_hx_f4(hx, x, rows * n_embd);
    } else if (s_j1 > 0) {
        hc_copy_x_to_hx_f4(hx, x, split_row * n_embd);
    } else {
        const size_t off = static_cast<size_t>(split_row) * static_cast<size_t>(n_embd);
        hc_copy_x_to_hx_f4(hx + off, x + off, (rows - split_row) * n_embd);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_j1 > 0) {
            uint32_t s1 = ++seq1[0];
            if (s1 == 0u) s1 = ++seq1[0];
            hc_poke_release_sys(&bell1->ring, s1);
            seq1[1] = s1;
            seq1[2] = static_cast<uint32_t>(s_unified);
        } else {
            seq1[1] = 0u;
            seq1[2] = 0u;
        }
        if (s_j2 > 0) {
            uint32_t s2 = ++seq2[0];
            if (s2 == 0u) s2 = ++seq2[0];
            hc_poke_release_sys(&bell2->ring, s2);
            seq2[1] = s2;
        } else {
            seq2[1] = 0u;
        }
    }
}

__global__ void __launch_bounds__(512)
hybrid_bell_add_dual_kernel(const ExpertBell* bell1, uint32_t* __restrict__ seq1,
                            const ExpertBell* bell2, uint32_t* __restrict__ seq2,
                            const float* hy, float* __restrict__ acc,
                            int split_floats, int total_floats) {
    const uint32_t s1 = seq1[1];
    const uint32_t u1 = seq1[2];
    const uint32_t s2 = seq2[1];
    if (s1 == 0u && s2 == 0u) {
        if (threadIdx.x == 0 && u1 != 0u) seq1[2] = 0u;
        return;
    }
    if (threadIdx.x == 0) {
        if (s1 != 0u) bell_wait(bell1, s1);
        if (s2 != 0u) bell_wait(bell2, s2);
    }
    __syncthreads();
    __threadfence_system();
    if (u1 != 0u && s1 != 0u) {
        for (int i = threadIdx.x; i < total_floats; i += blockDim.x) {
            acc[i] += *(volatile const float*) (hy + i);
        }
    } else {
        if (s1 != 0u) {
            for (int i = threadIdx.x; i < split_floats; i += blockDim.x) {
                acc[i] += *(volatile const float*) (hy + i);
            }
        }
        if (s2 != 0u) {
            for (int i = split_floats + threadIdx.x; i < total_floats; i += blockDim.x) {
                acc[i] += *(volatile const float*) (hy + i);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        seq1[1] = 0u;
        seq1[2] = 0u;
        seq2[1] = 0u;
    }
}

__global__ void __launch_bounds__(256)
hybrid_far_pull_kernel(const HybridColdFetch* __restrict__ fetch, const int* __restrict__ count,
                       size_t gu2_bytes, size_t d_bytes) {
    const int n_cnt = *count;
    for (int idx = static_cast<int>(blockIdx.y); idx < n_cnt; idx += static_cast<int>(gridDim.y)) {
        const HybridColdFetch f = fetch[idx];
        uint8_t* const dst = static_cast<uint8_t*>(f.dst);
        hc_copy_pcie_streaming(dst, static_cast<const uint8_t*>(f.gu_src), gu2_bytes);
        hc_copy_pcie_streaming(dst + gu2_bytes, static_cast<const uint8_t*>(f.d_src), d_bytes);
    }
}

}  // namespace

void hybrid_bell_plan_and_ring(const void* const* slots, const void* const* far_gu, const void* const* far_d,
                               const void* zero_slot, const int32_t* ids, float* w, int n_expert, int n_used,
                               int skip_from, int layer, const float* x, float* hx, int n_embd, int rows,
                               uint8_t* stage, size_t stage_stride, int max_gpu_stage, void** d_tab,
                               HybridColdFetch* d_fetch, int* d_nfetch, ExpertBell* bell, uint32_t* seq,
                               HybridColdCostModel cost, void* stream, bool tail_renorm, const float* escale) {
    hybrid_bell_plan_and_ring_kernel<<<1, 256, 0, cs(stream)>>>(
        slots, far_gu, far_d, zero_slot, ids, w, n_expert, n_used, skip_from, layer, x, hx, n_embd, rows,
        stage, stage_stride, max_gpu_stage, d_tab, d_fetch, d_nfetch, bell, seq, cost, tail_renorm, escale);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hybrid_bell_plan_and_ring: ") + cudaGetErrorString(e));
}

void hybrid_bell_plan_and_ring_dual(const void* const* slots, const void* const* far_gu, const void* const* far_d,
                                    const void* zero_slot, const int32_t* ids, float* w, int n_expert, int n_used,
                                    int skip_from, int layer, const float* x, float* hx, int n_embd, int rows,
                                    int split_row, uint8_t* stage, size_t stage_stride, int max_gpu_stage,
                                    void** d_tab, HybridColdFetch* d_fetch, int* d_nfetch, ExpertBell* bell1,
                                    uint32_t* seq1, ExpertBell* bell2, uint32_t* seq2, HybridColdCostModel cost,
                                    void* stream, bool tail_renorm, const float* escale) {
    hybrid_bell_plan_and_ring_dual_kernel<<<1, 256, 0, cs(stream)>>>(
        slots, far_gu, far_d, zero_slot, ids, w, n_expert, n_used, skip_from, layer, x, hx, n_embd, rows, split_row,
        stage, stage_stride, max_gpu_stage, d_tab, d_fetch, d_nfetch, bell1, seq1, bell2, seq2, cost, tail_renorm,
        escale);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hybrid_bell_plan_and_ring_dual: ") + cudaGetErrorString(e));
}

void hybrid_bell_add_dual(const ExpertBell* bell1, uint32_t* seq1, const ExpertBell* bell2, uint32_t* seq2,
                          const float* hy, float* acc, int split_floats, int total_floats, void* stream) {
    hybrid_bell_add_dual_kernel<<<1, 512, 0, cs(stream)>>>(
        bell1, seq1, bell2, seq2, hy, acc, split_floats, total_floats);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hybrid_bell_add_dual: ") + cudaGetErrorString(e));
}

void hybrid_far_pull(const HybridColdFetch* fetch, const int* count, int max_gpu_stage,
                     size_t gu2_bytes, size_t d_bytes, void* stream) {
    if (max_gpu_stage <= 0) return;
    const int cap = max_gpu_stage < kHybridColdMaxStage ? max_gpu_stage : kHybridColdMaxStage;
    const unsigned gy = static_cast<unsigned>(cap < 16 ? cap : 16);
    hybrid_far_pull_kernel<<<dim3(16u, gy), 256u, 0, cs(stream)>>>(
        fetch, count, gu2_bytes, d_bytes);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hybrid_far_pull: ") + cudaGetErrorString(e));
}

}  // namespace strata::poly

#endif
