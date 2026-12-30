// src/poly/bell_fast_cuda.cu - Vectorized 16-byte float4 / ld.global.cv.v4.f32 + 1-fence CUDA
// doorbell kernels (sm_70+ st.release.sys.global.u32, bit-exact IEEE-754 parity with baseline).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "bell_fast_policy.hpp"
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

__device__ __forceinline__ float bell_fast_raw_prob(const float* __restrict__ escale, int32_t e, float wk) {
    if (escale != nullptr && e >= 0) {
        const float s = escale[e];
        return (s != 0.0f && isfinite(s)) ? (wk / s) : 0.0f;
    }
    return wk;
}

__device__ __forceinline__ float bell_fast_renorm_scale(bool pruned, float wo, float wk) {
    if (pruned && isfinite(wo) && isfinite(wk) && wo > 0.0f && wk > 0.0f) {
        const float denom = fmaxf(wk, 6.103515625e-5f * wo);
        const float ratio = wo / denom;
        if (isfinite(ratio) && ratio > 0.0f) return ratio;
    }
    return 1.0f;
}

__device__ __forceinline__ float bell_fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void bell_poke_release_sys(volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    bell_poke(p, v);
    __threadfence_system();
#endif
}

__device__ __forceinline__ float4 ld_cv_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    const volatile float* vp = p;
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ void copy_x_to_hx_f4(float* hx, const float* x, int total) {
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

__device__ __forceinline__ void add_hy_to_acc_cv_f4(float* __restrict__ acc, const float* hy, int n) {
    if (n <= 0) return;
    if (((reinterpret_cast<uintptr_t>(hy) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(acc) & 15u) == 0u) &&
        ((n & 3) == 0)) {
        const int n4 = n >> 2;
        float4* __restrict__ acc4 = reinterpret_cast<float4*>(acc);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = ld_cv_f4(hy + (i << 2));
            float4 a = acc4[i];
            a.x += v.x;
            a.y += v.y;
            a.z += v.z;
            a.w += v.w;
            acc4[i] = a;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            acc[i] += *reinterpret_cast<const volatile float*>(hy + i);
        }
    }
}

__global__ void bell_ring_fast_kernel(const void* const* __restrict__ slots, const int32_t* __restrict__ ids,
                                      float* __restrict__ w, int n_expert, int n_used, int skip_from, int layer,
                                      const float* __restrict__ x, float* hx, int n, int rows, ExpertBell* bell,
                                      uint32_t* seq, bool tail_renorm, const float* __restrict__ escale) {
    __shared__ int jobs;
    if (threadIdx.x == 0) {
        if (bell_peek(&bell->abort)) {
            jobs = 0;
        } else {
            int j = 0;
            for (int t = 0; t < rows; ++t) {
                const int j0 = j;
                float w_orig = 0.0f;
                float w_kept = 0.0f;
                bool pruned = false;
                for (int u = 0; u < n_used; ++u) {
                    const int k = t * n_used + u;
                    const int32_t e = ids[k];
                    if (e < 0 || e >= n_expert) continue;
                    const float wk = w[k];
                    const float rk = tail_renorm ? bell_fast_raw_prob(escale, e, wk) : 0.0f;
                    if (tail_renorm) w_orig += rk;
                    if (slots[e]) {
                        if (tail_renorm) w_kept += rk;
                    } else if (u < skip_from) {
                        if (j < kBellJobs) {
                            if (tail_renorm) w_kept += rk;
                            bell->e[j] = e;
                            bell->row[j] = t;
                            bell->w[j] = wk;
                            ++j;
                        }
                    } else {
                        pruned = true;
                    }
                }
                if (tail_renorm) {
                    const float sc = bell_fast_renorm_scale(pruned, w_orig, w_kept);
                    if (sc != 1.0f) {
                        for (int u = 0; u < n_used; ++u) {
                            const int k = t * n_used + u;
                            const int32_t e = ids[k];
                            if (e >= 0 && e < n_expert && slots[e]) w[k] *= sc;
                        }
                        for (int i = j0; i < j; ++i) bell->w[i] *= sc;
                    }
                }
            }
            jobs = j;
            if (j > 0) {
                bell->layer = layer;
                bell->n = j;
                bell->rows = rows;
            }
        }
    }
    __syncthreads();
    if (jobs == 0) {
        if (threadIdx.x == 0) seq[1] = 0;
        return;
    }
    copy_x_to_hx_f4(hx, x, rows * n);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = ++seq[0];
        if (s == 0) s = ++seq[0];
        bell_poke_release_sys(&bell->ring, s);
        seq[1] = s;
    }
}

__global__ void bell_add_fast_kernel(const ExpertBell* bell, const uint32_t* __restrict__ seq, const float* hy,
                                     float* __restrict__ acc, int n) {
    const uint32_t s = seq[1];
    if (s == 0) return;
    if (threadIdx.x == 0) bell_wait(bell, s);
    __syncthreads();
    __threadfence_system();
    add_hy_to_acc_cv_f4(acc, hy, n);
}

__global__ void bell_ring_defer_fast_kernel(const void* const* __restrict__ slots, const int32_t* __restrict__ ids,
                                            float* __restrict__ w, int n_expert, int n_used, int skip_from,
                                            int defer_from, int layer, const float* __restrict__ x, float* hx0,
                                            float* hx1, int n, int rows, ExpertBell* bell, uint32_t* seq,
                                            bool tail_renorm, const float* __restrict__ escale, bool independent) {
    __shared__ int s_n_imm, s_n_def;
    __shared__ uint32_t s_ring;
    __shared__ int e_all[kBellJobs], r_all[kBellJobs], rk_all[kBellJobs];
    __shared__ float w_all[kBellJobs];
    __shared__ uint8_t is_def[kBellJobs];
    if (threadIdx.x == 0) {
        if (bell_peek(&bell->abort)) {
            s_n_imm = 0;
            s_n_def = 0;
            s_ring = 0;
            seq[1] = 0;
            seq[3] = 0;
        } else {
            int total_m = 0;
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
                    const float rk = tail_renorm ? bell_fast_raw_prob(escale, e, wk) : 0.0f;
                    if (tail_renorm) w_orig += rk;
                    if (slots[e]) {
                        if (tail_renorm) w_kept += rk;
                    } else if (u < skip_from) {
                        if (total_m < kBellJobs) {
                            if (tail_renorm) w_kept += rk;
                            e_all[total_m] = e;
                            r_all[total_m] = t;
                            rk_all[total_m] = u;
                            w_all[total_m] = wk;
                            ++total_m;
                        }
                    } else {
                        pruned = true;
                    }
                }
                if (tail_renorm) {
                    const float sc = bell_fast_renorm_scale(pruned, w_orig, w_kept);
                    if (sc != 1.0f) {
                        for (int u = 0; u < n_used; ++u) {
                            const int k = t * n_used + u;
                            const int32_t e = ids[k];
                            if (e >= 0 && e < n_expert && slots[e]) w[k] *= sc;
                        }
                        for (int i = m0; i < total_m; ++i) w_all[i] *= sc;
                    }
                }
            }
            int n_imm = 0, n_def = 0;
            for (int i = 0; i < total_m; ++i) {
                const bool d = defer_miss(e_all, rk_all, total_m, i, defer_from, independent);
                is_def[i] = d ? 1 : 0;
                if (d) ++n_def;
                else ++n_imm;
            }
            s_n_imm = n_imm;
            s_n_def = n_def;
            if (total_m > 0) {
                uint32_t s = ++seq[0];
                if (s == 0) s = ++seq[0];
                s_ring = s;
                BellDeferSlot& ds = bell->dslot[s & 1u];
                int pi = 0, pd = n_imm;
                for (int i = 0; i < total_m; ++i) {
                    const int p = is_def[i] ? pd++ : pi++;
                    ds.e[p] = e_all[i];
                    ds.row[p] = r_all[i];
                    ds.w[p] = w_all[i];
                }
                ds.layer = layer;
                ds.n_imm = n_imm;
                ds.n_def = n_def;
                ds.rows = rows;
            } else {
                s_ring = 0;
                seq[1] = 0;
                seq[3] = 0;
            }
        }
    }
    __syncthreads();
    if (s_ring == 0) return;
    float* const hx = (s_ring & 1u) ? hx1 : hx0;
    copy_x_to_hx_f4(hx, x, rows * n);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        bell_poke_release_sys(&bell->ring, s_ring);
        seq[1] = s_n_imm > 0 ? s_ring : 0;
        seq[3] = s_n_def > 0 ? s_ring : 0;
    }
}

__global__ void bell_add_defer_fast_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                           float* __restrict__ imm_acc, const float* hy_def0, const float* hy_def1,
                                           float* __restrict__ def_acc, int n) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        if (s_imm != 0) {
            add_hy_to_acc_cv_f4(imm_acc, hy_imm, n);
        }
        if (s_def != 0 && def_acc != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            add_hy_to_acc_cv_f4(def_acc, hd, n);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        seq[2] = seq[3];
        seq[3] = 0;
        seq[1] = 0;
    }
}

__global__ void bell_add_q4_defer_fast_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                              float* __restrict__ fo, const float* hy_def0, const float* hy_def1,
                                              float* __restrict__ r, const float* __restrict__ prev_inj,
                                              int n_embd, int hc, int rows) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        if (s_imm != 0) {
            add_hy_to_acc_cv_f4(fo, hy_imm, rows * n_embd);
        }
        if (s_def != 0 && r != nullptr && prev_inj != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            for (int t = 0; t < rows; ++t) {
                float gw[8];
                const int nh = hc <= 8 ? hc : 8;
                for (int c = 0; c < nh; ++c) {
                    gw[c] = 2.0f * bell_fast_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                }
                const float* const bo = hd + (size_t) t * n_embd;
                float* const r_base = r + (size_t) t * hc * n_embd;
                if (n_embd > 0 &&
                    ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(r_base) & 15u) == 0u) &&
                    ((n_embd & 3) == 0)) {
                    const int n4 = n_embd >> 2;
                    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                        const float4 d = ld_cv_f4(bo + (i << 2));
                        for (int c = 0; c < nh; ++c) {
                            float4* const rp = reinterpret_cast<float4*>(r_base + (size_t) c * n_embd) + i;
                            float4 rv = *rp;
                            const float g = gw[c];
                            rv.x = fmaf(d.x, g, rv.x);
                            rv.y = fmaf(d.y, g, rv.y);
                            rv.z = fmaf(d.z, g, rv.z);
                            rv.w = fmaf(d.w, g, rv.w);
                            *rp = rv;
                        }
                        for (int c = nh; c < hc; ++c) {
                            const float g = 2.0f * bell_fast_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                            float4* const rp = reinterpret_cast<float4*>(r_base + (size_t) c * n_embd) + i;
                            float4 rv = *rp;
                            rv.x = fmaf(d.x, g, rv.x);
                            rv.y = fmaf(d.y, g, rv.y);
                            rv.z = fmaf(d.z, g, rv.z);
                            rv.w = fmaf(d.w, g, rv.w);
                            *rp = rv;
                        }
                    }
                } else {
                    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
                        const float d = *reinterpret_cast<const volatile float*>(bo + i);
                        for (int c = 0; c < nh; ++c) {
                            r_base[(size_t) c * n_embd + i] = fmaf(d, gw[c], r_base[(size_t) c * n_embd + i]);
                        }
                        for (int c = nh; c < hc; ++c) {
                            const float g = 2.0f * bell_fast_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                            r_base[(size_t) c * n_embd + i] = fmaf(d, g, r_base[(size_t) c * n_embd + i]);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        seq[2] = seq[3];
        seq[3] = 0;
        seq[1] = 0;
    }
}

}  // namespace

void bell_ring_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used, int skip_from,
                    int layer, const float* x, float* hx, int n, ExpertBell* bell, uint32_t* seq, void* stream,
                    int rows, bool tail_renorm, const float* escale) {
    bell_ring_fast_kernel<<<1, 256, 0, cs(stream)>>>(slots, ids, w, n_expert, n_used, skip_from, layer, x, hx, n, rows,
                                                     bell, seq, tail_renorm, escale);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_ring_fast: ") + cudaGetErrorString(e));
}

void bell_add_fast(const ExpertBell* bell, const uint32_t* seq, const float* hy, float* acc, int n, void* stream) {
    bell_add_fast_kernel<<<1, 512, 0, cs(stream)>>>(bell, seq, hy, acc, n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_add_fast: ") + cudaGetErrorString(e));
}

void bell_ring_defer_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used,
                          int skip_from, int defer_from, int layer, const float* x, float* hx0, float* hx1, int n,
                          ExpertBell* bell, uint32_t* seq, void* stream, int rows, bool tail_renorm,
                          const float* escale) {
    bell_ring_defer_fast_kernel<<<1, 256, 0, cs(stream)>>>(slots, ids, w, n_expert, n_used, skip_from, defer_from,
                                                           layer, x, hx0, hx1, n, rows, bell, seq, tail_renorm, escale,
                                                           false);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_ring_defer_fast: ") + cudaGetErrorString(e));
}

void bell_ring_defer_rows_fast(const void* const* slots, const int32_t* ids, float* w, int n_expert, int n_used,
                               int skip_from, int defer_from, int layer, const float* x, float* hx0, float* hx1,
                               int n, ExpertBell* bell, uint32_t* seq, void* stream, int rows, bool tail_renorm,
                               const float* escale) {
    bell_ring_defer_fast_kernel<<<1, 256, 0, cs(stream)>>>(slots, ids, w, n_expert, n_used, skip_from, defer_from,
                                                           layer, x, hx0, hx1, n, rows, bell, seq, tail_renorm, escale,
                                                           true);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_ring_defer_rows_fast: ") + cudaGetErrorString(e));
}

void bell_add_defer_fast(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* imm_acc,
                         const float* hy_def0, const float* hy_def1, float* def_acc, int n, void* stream) {
    bell_add_defer_fast_kernel<<<1, 512, 0, cs(stream)>>>(bell, seq, hy_imm, imm_acc, hy_def0, hy_def1, def_acc, n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_add_defer_fast: ") + cudaGetErrorString(e));
}

void bell_add_q4_defer_fast(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                            const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                            int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    bell_add_q4_defer_fast_kernel<<<1, 512, 0, cs(stream)>>>(bell, seq, hy_imm, fo, hy_def0, hy_def1, r, prev_inj,
                                                             n_embd, hc, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("bell_add_q4_defer_fast: ") + cudaGetErrorString(e));
}

}  // namespace strata::poly

#endif
