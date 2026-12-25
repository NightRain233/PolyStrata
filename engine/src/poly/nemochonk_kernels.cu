// src/poly/nemochonk_kernels.cu - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#include "nemochonk_kernels.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const char* s = cudaGetErrorString(e);
        throw std::runtime_error(std::string("nemochonk ") + what + ": " + (s ? s : "unknown error"));
    }
}

__global__ void hc3_sum_kernel(const float* __restrict__ r, const float* __restrict__ w, float* __restrict__ cur,
                               int n_embd, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    const float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    float sum = w[0] * p[0] + w[1] * p[n_embd] + w[2] * p[2 * n_embd];
    cur[(size_t) t * n_embd + (size_t) d] = sum;
}

__device__ __forceinline__ float block_sum_n(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int) (blockDim.x / kWarp); ++k) s += part[k];
    __syncthreads();
    return s;
}

__host__ __device__ __forceinline__ int sum_threads_n(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

struct Q81BlockM {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockM) == 36, "q8_1 block size");

__device__ __forceinline__ void q81_store(float xi, int i, void* xq) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    Q81BlockM* y = (Q81BlockM*) xq;
    y[i / 32].qs[i % 32] = q;
    if ((i % 32) == 0) y[i / 32].ds = strata::kernels::q8_1_ds(d, sum);
}

template <bool DUAL>
__global__ void hc3_pre_norm_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                    const float* __restrict__ na, const float* __restrict__ wm,
                                    const float* __restrict__ nm, float* __restrict__ xn,
                                    float* __restrict__ shortcut, void* __restrict__ xq,
                                    void* __restrict__ xq_short, int n_embd, int rows, float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        sa += a * a;
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            sb += b * b;
        }
    }
    sa = block_sum_n(sa, part);
    if (DUAL) sb = block_sum_n(sb, part);
    const float sca = 1.0f / sqrtf(sa / (float) n_embd + eps);
    const float scb = DUAL ? 1.0f / sqrtf(sb / (float) n_embd + eps) : 0.0f;
    float* xa = xn + (size_t) t * (size_t) n_embd;
    float* xs = DUAL ? shortcut + (size_t) t * (size_t) n_embd : nullptr;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        const float xi = na ? a * sca * na[d] : a * sca;
        xa[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            const float xs_i = nm ? b * scb * nm[d] : b * scb;
            xs[d] = xs_i;
            if (xq_short) q81_store(xs_i, t * n_embd + d, xq_short);
        }
    }
}

__global__ void hc3_write_ffn_norm_kernel(float* __restrict__ r, const float* __restrict__ mix,
                                          const float* __restrict__ w, const float* __restrict__ update,
                                          const float* __restrict__ wf, const float* __restrict__ nf,
                                          float* __restrict__ xn, void* __restrict__ xq, int n_embd, int rows,
                                          float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    float* p = r + (size_t) t * 3u * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float r0 = p[d], r1 = p[n_embd + d], r2 = p[2 * n_embd + d];
        const float u = update[(size_t) t * (size_t) n_embd + (size_t) d];
        p[d] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
        p[n_embd + d] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
        p[2 * n_embd + d] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
    }
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* x = xn + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        const float xi = nf ? v * scale * nf[d] : v * scale;
        x[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
    }
}

__global__ void hc3_head_norm_kernel(const float* __restrict__ r, const float* __restrict__ w,
                                     const float* __restrict__ norm, float* __restrict__ h, int n_embd, int rows,
                                     float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* y = h + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        y[d] = norm ? v * scale * norm[d] : v * scale;
    }
}

__global__ void hc3_write_kernel(float* __restrict__ r, const float* __restrict__ mix, const float* __restrict__ w,
                                 const float* __restrict__ update, const float* __restrict__ extra, int n_embd,
                                 int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    float u = update[(size_t) t * n_embd + (size_t) d];
    if (extra) u = u + extra[(size_t) t * n_embd + (size_t) d] * 1.0f;
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
    p[n_embd] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
    p[2 * n_embd] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
}

__global__ void sqrelu_clamp_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = tanhf(x[i] / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    y[i] = z * z;
}

__global__ void l2_norm_rows_kernel(float* __restrict__ x, int width, float eps, float extra_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + (size_t) row * width;
    float v = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += blockDim.x) p[i] *= scale;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

template <int PER>
__global__ void __launch_bounds__(256)
    gdp_recurrence_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vv,
                          const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                          const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out, int rows,
                          int heads, int dim, int v_dim, int r, float* __restrict__ snap, size_t snap_stride,
                          unsigned snaps, bool ro_mode) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j0 = ((int) blockIdx.x % cols_per_head) * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads) return;
    const bool has0 = j0 < v_dim;
    const bool has1 = j1 < v_dim;
    extern __shared__ float sh[];
    float* qs = sh;                  // dim
    float* ks = sh + dim;            // dim, reused per update

    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    float* col0 = has0 ? (s + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim) : nullptr;
    float* col1 = has1 ? (col0 + dim) : nullptr;
    float c0[PER], c1[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = has0 ? col0[lane + k * kWarp] : 0.0f;
        c1[k] = has1 ? col1[lane + k * kWarp] : 0.0f;
    }

    for (int t = 0; t < rows; ++t) {
        if (out && qn) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                qs[i] = qn[(size_t) t * k_row + (size_t) h * dim + i];
        }
        __syncthreads();
        float g0 = 0.0f;
        if (lane == 0) g0 = expf(softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]);
        g0 = __shfl_sync(0xffffffffu, g0, 0, kWarp);
        for (int u = 0; u < r; ++u) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = kn[((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim + i];
            __syncthreads();
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0)
                bt = 1.0f / (1.0f + expf(-beta[((size_t) t * r + (size_t) u) * heads + h]));
            bt = __shfl_sync(0xffffffffu, bt, 0, kWarp);
            float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk0 += c0[k] * decay * ks[i];
                sk1 += c1[k] * decay * ks[i];
            }
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j0;
            const float v0 = has0 ? vv[vat] : 0.0f;
            const float v1 = has1 ? vv[vat + 1] : 0.0f;
            const float d0 = (v0 - sk0) * bt;
            const float d1 = (v1 - sk1) * bt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c0[k] = c0[k] * decay + ks[i] * d0;
                c1[k] = c1[k] * decay + ks[i] * d1;
                if (out && qn && u == r - 1) {
                    o0 += c0[k] * qs[i];
                    o1 += c1[k] * qs[i];
                }
            }
            if (u == r - 1) {
                if (out && qn) {
                    o0 = warp_sum(o0);
                    o1 = warp_sum(o1);
                    if (lane == 0 && has0) {
                        const size_t oat = (size_t) t * v_row + (size_t) h * v_dim + (size_t) j0;
                        out[oat] = o0;
                        if (has1) out[oat + 1] = o1;
                    }
                }
                if (has0 && snap && ((snaps >> t) & 1u)) {
                    // The state after token t, for a rejected draft to put back: a slot a token, snap_stride apart.
                    const int slot = __popc(snaps & ((1u << t) - 1u));
                    float* sd0 = snap + (size_t) slot * snap_stride + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
                    float* sd1 = sd0 + dim;
#pragma unroll
                    for (int k = 0; k < PER; ++k) {
                        sd0[lane + k * kWarp] = c0[k];
                        if (has1) sd1[lane + k * kWarp] = c1[k];
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!ro_mode && has0) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            col0[lane + k * kWarp] = c0[k];
            if (has1) col1[lane + k * kWarp] = c1[k];
        }
    }
}

// Zero-barrier 128-bit float4 specialization for dim == 128, r == 3, no snapshots (any rows >= 1):
// handles decode (rows=1), read-only verify (RO_MODE=true), commit_ro_verify (WRITE_OUT=false), and prompt prefill
// with 0 shared memory, 0 __syncthreads(), and identical accumulation order across all row counts.
#if !defined(__HIPCC__)
template <bool RO_MODE, bool WRITE_OUT>
__global__ void __launch_bounds__(256)
    gdp_recurrence_f4_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                             const float* __restrict__ vv, const float* __restrict__ alpha,
                             const float* __restrict__ beta, const float* __restrict__ dt,
                             const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out,
                             int rows, int heads, int v_dim) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j0 = ((int) blockIdx.x % cols_per_head) * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads) return;
    const bool has0 = j0 < v_dim;
    const bool has1 = j1 < v_dim;
    if (!has0) return;

    const size_t k_row = (size_t) heads * 128u;
    const size_t v_row = (size_t) heads * (size_t) v_dim;
    float4* col0 = reinterpret_cast<float4*>(s + ((size_t) h * (size_t) v_dim + (size_t) j0) * 128u);
    float4* col1 = has1 ? (col0 + 32) : nullptr;
    float4 c0 = col0[lane];
    float4 c1 = has1 ? col1[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float dt_h = dt[h];
    const float ssm_a_h = ssm_a[h];

    for (int t = 0; t < rows; ++t) {
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (WRITE_OUT) {
            qv = reinterpret_cast<const float4*>(qn + (size_t) t * k_row + (size_t) h * 128u)[lane];
        }
        float g0 = 0.0f;
        if (lane == 0) g0 = expf(softplusf(alpha[(size_t) t * (size_t) heads + (size_t) h] + dt_h) * ssm_a_h);
        g0 = __shfl_sync(0xffffffffu, g0, 0, kWarp);

#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv =
                reinterpret_cast<const float4*>(kn + ((size_t) t * 3u + (size_t) u) * k_row + (size_t) h * 128u)[lane];
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0)
                bt = 1.0f / (1.0f + expf(-beta[((size_t) t * 3u + (size_t) u) * (size_t) heads + (size_t) h]));
            bt = __shfl_sync(0xffffffffu, bt, 0, kWarp);
            float sk0 = (c0.x * kv.x + c0.y * kv.y + c0.z * kv.z + c0.w * kv.w) * decay;
            float sk1 = (c1.x * kv.x + c1.y * kv.y + c1.z * kv.z + c1.w * kv.w) * decay;
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * 3u + (size_t) u) * v_row + (size_t) h * (size_t) v_dim + (size_t) j0;
            const float v0 = vv[vat];
            const float v1 = has1 ? vv[vat + 1] : 0.0f;
            const float d0 = (v0 - sk0) * bt;
            const float d1 = (v1 - sk1) * bt;
            c0.x = fmaf(kv.x, d0, c0.x * decay);
            c0.y = fmaf(kv.y, d0, c0.y * decay);
            c0.z = fmaf(kv.z, d0, c0.z * decay);
            c0.w = fmaf(kv.w, d0, c0.w * decay);
            if (has1) {
                c1.x = fmaf(kv.x, d1, c1.x * decay);
                c1.y = fmaf(kv.y, d1, c1.y * decay);
                c1.z = fmaf(kv.z, d1, c1.z * decay);
                c1.w = fmaf(kv.w, d1, c1.w * decay);
            }
            if constexpr (WRITE_OUT) {
                if (u == 2) {
                    float o0 = warp_sum(c0.x * qv.x + c0.y * qv.y + c0.z * qv.z + c0.w * qv.w);
                    float o1 = has1 ? warp_sum(c1.x * qv.x + c1.y * qv.y + c1.z * qv.z + c1.w * qv.w) : 0.0f;
                    if (lane == 0) {
                        const size_t oat = (size_t) t * v_row + (size_t) h * (size_t) v_dim + (size_t) j0;
                        out[oat] = o0;
                        if (has1) out[oat + 1] = o1;
                    }
                }
            }
        }
    }
    if constexpr (!RO_MODE) {
        col0[lane] = c0;
        if (has1) col1[lane] = c1;
    }
}
#endif

__global__ void gdp_gate_norm_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                     const float* __restrict__ norm_w, float* __restrict__ y, int rows, int heads,
                                     int v_dim, float eps) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    // NemoChonk's graph multiplies the output by SiLU(gate) before the per-head RMS norm.
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        y[base + (size_t) i] = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
    }
}

__device__ __forceinline__ void load_half8(const __half* __restrict__ p, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

// Vectorized warp attention for a prompt row: one warp per (row, head), each lane holds 8 contiguous values so
// K and V loads are single 16-byte accesses (head_dim 256), two keys unrolled to overlap dot and softmax.
// A row of 8 values at `key`, from a Q8_0 cache when its codes are given, else from the fp16 one.
__device__ __forceinline__ void load_kv8(const int8_t* __restrict__ c8, const uint16_t* __restrict__ s8,
                                        const __half* __restrict__ h16, long long key, size_t dim, int lane,
                                        float* out) {
    if (c8) {
        const size_t base = (size_t) key * dim + (size_t) lane * 8;
        const float sc = __half2float(*reinterpret_cast<const __half*>(s8 + (size_t) key * (dim / 32) + (size_t) lane / 4));
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) c8[base + j] * sc;
    } else {
        load_half8(h16 + (size_t) key * dim + (size_t) lane * 8, out);
    }
}

template <bool DENSE>
__device__ __forceinline__ void attend_row_impl(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                                int sel_stride, int top_k, long long pos, int rows, int n_head,
                                                int head_dim, float scale, float* __restrict__ out,
                                                const int8_t* __restrict__ kc8 = nullptr,
                                                const uint16_t* __restrict__ ks8 = nullptr,
                                                const int8_t* __restrict__ vc8 = nullptr,
                                                const uint16_t* __restrict__ vs8 = nullptr) {
    // Heads on x: the blocks running together are the heads of one row, reading the same K/V rows (L2).
    const int t = (int) blockIdx.y;
    const int h = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const size_t dim = (size_t) head_dim;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    qv[0] = qa.x; qv[1] = qa.y; qv[2] = qa.z; qv[3] = qa.w;
    qv[4] = qb.x; qv[5] = qb.y; qv[6] = qb.z; qv[7] = qb.w;
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long n_keys = DENSE ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = DENSE ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const long long at = pos + t;
    auto one = [&](long long key) {
        if (key < 0 || (!DENSE && key > at)) return;
        float xv[8], vv[8];
        load_kv8(kc8, ks8, kh, key, dim, lane, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_kv8(vc8, vs8, vh, key, dim, lane, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    long long kk = 0;
    for (; kk + 1 < n_keys; kk += 2) {
        const long long k0 = DENSE ? kk : (long long) srow[kk];
        const long long k1 = DENSE ? kk + 1 : (long long) srow[kk + 1];
        const bool ok0 = k0 >= 0 && (DENSE || k0 <= at);
        const bool ok1 = k1 >= 0 && (DENSE || k1 <= at);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_kv8(kc8, ks8, kh, k0, dim, lane, x0);
        load_kv8(kc8, ks8, kh, k1, dim, lane, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_kv8(vc8, vs8, vh, k0, dim, lane, v0);
        load_kv8(vc8, vs8, vh, k1, dim, lane, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < n_keys) {
        const long long key = DENSE ? kk : (long long) srow[kk];
        one(key);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<float4*>(orow) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(orow + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
}

__global__ void attend_kernel_dense(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                    int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                    float scale, float* out, const int8_t* kc8 = nullptr,
                                    const uint16_t* ks8 = nullptr, const int8_t* vc8 = nullptr,
                                    const uint16_t* vs8 = nullptr) {
    attend_row_impl<true>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out, kc8, ks8,
                                          vc8, vs8);
}
__global__ void attend_kernel_sparse(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                     int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                     float scale, float* out, const int8_t* kc8 = nullptr,
                                     const uint16_t* ks8 = nullptr, const int8_t* vc8 = nullptr,
                                     const uint16_t* vs8 = nullptr) {
    attend_row_impl<false>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out, kc8, ks8,
                                          vc8, vs8);
}

// Generic head_dim (multiple of 32, up to 256): lane reads strided values.
__global__ void attend_kernel_generic(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                      const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                                      int top_k, int dense_rows, long long pos, int rows, int n_head, int head_dim,
                                      float scale, float* __restrict__ out,
                                      const int8_t* __restrict__ kc8 = nullptr,
                                      const uint16_t* __restrict__ ks8 = nullptr,
                                      const int8_t* __restrict__ vc8 = nullptr,
                                      const uint16_t* __restrict__ vs8 = nullptr) {
    // Heads on x: the blocks running together are the heads of one row, reading the same K/V rows (L2).
    const int t = (int) blockIdx.y;
    const int h = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const int per = head_dim / kWarp;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = 0.0f;
    for (int k = 0; k < per; ++k) qv[k] = qrow[lane + k * kWarp];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    const bool dense = t < dense_rows;
    const long long n_keys = dense ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = dense ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    for (long long kk = 0; kk < n_keys; ++kk) {
        const long long key = dense ? kk : (long long) srow[kk];
        if (key < 0 || key > pos + t) continue;
        const __half* kh = reinterpret_cast<const __half*>(kc) + (size_t) key * (size_t) head_dim;
        const __half* vh = reinterpret_cast<const __half*>(vc) + (size_t) key * (size_t) head_dim;
        const size_t krow = (size_t) key * (size_t) head_dim;
        const size_t srow8 = (size_t) key * (size_t) (head_dim / 32);
        float dot = 0.0f;
        for (int k = 0; k < per; ++k)
            dot += qv[k] * (kc8 ? (float) kc8[krow + lane + k * kWarp] * __half2float(*reinterpret_cast<const __half*>(ks8 + srow8 + k))
                               : __half2float(kh[lane + k * kWarp]));
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(dot - mn);
        l = l * alpha + p;
        m = mn;
        for (int k = 0; k < per; ++k)
            acc[k] = acc[k] * alpha +
                     p * (vc8 ? (float) vc8[krow + lane + k * kWarp] * __half2float(*reinterpret_cast<const __half*>(vs8 + srow8 + k))
                              : __half2float(vh[lane + k * kWarp]));
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int k = 0; k < per; ++k) orow[lane + k * kWarp] = acc[k] * inv;
}

// Split-K attention for a single decode row: one warp per (head, split), then combine partial softmax statistics
// per head.  head_dim is 256 (8 contiguous values a lane).
constexpr int kAttSplits = 32;
#if defined(__HIPCC__) && defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ == 64
constexpr int kAttSplitLaunchBounds = 64;
#else
constexpr int kAttSplitLaunchBounds = kWarp;
#endif

__global__ void __launch_bounds__(kAttSplitLaunchBounds)
attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                    const int32_t* __restrict__ sel, int n_keys, int dense, long long pos, int n_head, float scale,
                    int n_splits, int per_split, float* __restrict__ pm, float* __restrict__ pl,
                    float* __restrict__ pacc, const int8_t* __restrict__ kc8 = nullptr,
                    const uint16_t* __restrict__ ks8 = nullptr, const int8_t* __restrict__ vc8 = nullptr,
                    const uint16_t* __restrict__ vs8 = nullptr) {
    // Heads on x: the blocks running together are the heads of one split, reading the same K/V rows (L2).
    const int h = (int) blockIdx.x;
    const int s = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (h >= n_head) return;
    const size_t dim = 256;
    const float* qrow = q + (size_t) h * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const int first = s * per_split;
    const int last = min(first + per_split, n_keys);
    auto one = [&](long long key) {
        if (key < 0 || (!dense && key > pos)) return;
        float xv[8], vv[8];
        load_kv8(kc8, ks8, kh, key, dim, lane, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_kv8(vc8, vs8, vh, key, dim, lane, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    int kk = first;
    for (; kk + 1 < last; kk += 2) {
        const long long k0 = dense ? kk : (long long) sel[kk];
        const long long k1 = dense ? kk + 1 : (long long) sel[kk + 1];
        const bool ok0 = k0 >= 0 && (dense || k0 <= pos);
        const bool ok1 = k1 >= 0 && (dense || k1 <= pos);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_kv8(kc8, ks8, kh, k0, dim, lane, x0);
        load_kv8(kc8, ks8, kh, k1, dim, lane, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_kv8(vc8, vs8, vh, k0, dim, lane, v0);
        load_kv8(vc8, vs8, vh, k1, dim, lane, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < last) {
        const long long key = dense ? kk : (long long) sel[kk];
        if (key >= 0 && (dense || key <= pos)) one(key);
    }
    const int idx = h * n_splits + s;
    if (lane == 0) {
        pm[idx] = m;
        pl[idx] = l;
    }
    float* dst = pacc + (size_t) idx * dim + lane * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void attend_split_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                            const float* __restrict__ pacc, int n_head, int n_splits, int dim,
                                            float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    __shared__ float w[64];
    __shared__ float inv_l;
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, pm[h * n_splits + s]);
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ms = pm[h * n_splits + s];
            const float ws = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(ms - mx);
            w[s] = ws;
            L += ws * pl[h * n_splits + s];
        }
        inv_l = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    if (d < dim) {
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s)
            sum += w[s] * pacc[((size_t) h * n_splits + s) * (size_t) dim + d];
        out[(size_t) h * dim + d] = sum * inv_l;
    }
}

// ---- RDNA4 matrix-core prompt attention ------------------------------------
// NemoChonk has 16 query heads sharing one KV head with 256-value heads.  One query token's 16 heads fill a
// 16-row tile, so Q*K^T and P*V run on gfx12's 16x16x16 FP16 WMMA with the K/V rows read once for all 16 heads,
// instead of the scalar warp path reading them once per head.  Q and P are split into FP16 hi+lo pairs (two WMMA
// steps, giving FP32-level precision); Q8_0 caches enter as exact int8-to-FP16 codes with their scales applied in
// FP32.  Dense rows walk keys 0..pos+t causally, sparse rows walk `sel[t*sel_stride + 0..top_k)`.  The head-major
// block lattice of the scalar path is not used here: one block handles all 16 heads of one row.  See
// src/kernels/cuda/qsa_prompt_attn.cu (Strata's RDNA4 prompt attention) for the same layout and barrier pattern.
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define NEMO_WMMA12 1
#else
#define NEMO_WMMA12 0
#endif
constexpr int kAWarp = 32;
constexpr int kAWarps = 4;
constexpr int kAThreads = kAWarps * kAWarp;
constexpr int kAG = 16;
constexpr int kADim = 256;
constexpr int kAChunk = 32;
#if NEMO_WMMA12
using nemo_wh8 = _Float16 __attribute__((ext_vector_type(8)));
using nemo_wf8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ nemo_wf8 nemo_wf8_zero() {
    return nemo_wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}
__device__ __forceinline__ nemo_wf8 nemo_wh8_wmma(nemo_wh8 a, nemo_wh8 b, nemo_wf8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ nemo_wh8 nemo_wh8_zero() {
    nemo_wh8 z;
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = (_Float16) 0.0f;
    return z;
}
__device__ __forceinline__ nemo_wh8 nemo_i8_to_wh8(uint32_t lo, uint32_t hi) {
    nemo_wh8 h;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = (_Float16) (int) (int8_t) (lo >> (8 * i));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[4 + i] = (_Float16) (int) (int8_t) (hi >> (8 * i));
    return h;
}
struct alignas(16) WmmaAttnSmem {
    float part[kAWarps][kAG][kAChunk + 1];   // per-warp QK partial (before scale / kscale)
    float p[kAG][kAChunk + 1];               // softmax weights for the current chunk
    float vs[kAWarps][kAChunk][2];           // Q8_0 V scales per cell and per 32-dim group
    float mrow[kAG];
    float lsum[kAG];
    float alpha[kAG];
    float qmax[kAWarps];
    uint8_t valid[kAChunk];
    union {
        _Float16 h[kAWarps][kAChunk][72];    // fp16 KV: 64 values a cell, padded stride
        int8_t c[kAWarps][kAChunk][80];      // Q8_0 KV: 64 codes a cell, padded stride
    } v;
};
#endif  // NEMO_WMMA12

template <bool Q8, bool SPLIT>
__global__ void __launch_bounds__(kAThreads) attend_wmma12_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    const int8_t* __restrict__ k_codes, const uint16_t* __restrict__ k_scales, const int8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_scales, const int32_t* __restrict__ sel, int sel_stride, int top_k,
    int dense_rows, long long pos, int rows, float scale_log2, float* __restrict__ out) {
#if NEMO_WMMA12
    __shared__ WmmaAttnSmem S;
    const int qi = (int) blockIdx.x;
    if (qi >= rows) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int col = lane & 15, half = lane >> 4;   // D column / k-half (gfx12 WMMA layout)
    const long long at = pos + (long long) qi;
    const bool dense = qi < dense_rows;
    const long long nll = dense ? (pos + (long long) qi + 1) : (long long) top_k;
    if (nll <= 0) return;
    const int n_keys = (int) nll;
    const int32_t* sel_row = dense ? nullptr : sel + (size_t) qi * (size_t) sel_stride;
    const int n_chunks = (n_keys + kAChunk - 1) / kAChunk;
    const float* qrow = q + (size_t) qi * (size_t) (kAG * kADim);
    float* orow = out + (size_t) qi * (size_t) (kAG * kADim);

    auto cell_key = [&](int c) -> int {
        if (c < 0 || c >= n_keys) return -1;
        const int key = dense ? c : sel_row[c];
        return (key >= 0 && (long long) key <= at) ? key : -1;
    };

    // Q tile: this wave holds dims [64*warp, 64*warp+64), rows = the 16 query heads.
    float qm = 0.0f;
    for (int i = tid; i < kAG * kADim; i += kAThreads) qm = fmaxf(qm, fabsf(qrow[i]));
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    if (tid < kAG) {
        S.mrow[tid] = -INFINITY;
        S.lsum[tid] = 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        int e = 0;
        frexpf(qm, &e);
        qe = e;
    }
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);
    nemo_wh8 qh[4], ql[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const float* qp = qrow + (size_t) col * kADim + (size_t) warp * 64 + kk * 16 + half * 8;
        const float4 a = *reinterpret_cast<const float4*>(qp);
        const float4 b = *reinterpret_cast<const float4*>(qp + 4);
        const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    nemo_wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = nemo_wf8_zero();

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kAChunk;
        if (tid < kAChunk) S.valid[tid] = (uint8_t) (cell_key(c0 + tid) >= 0);

        // Stage this warp's 64-value V slice for all 32 cells of the chunk (lane = cell).
        {
            const int key = cell_key(c0 + lane);
            if constexpr (!Q8) {
                uint4* dst = reinterpret_cast<uint4*>(&S.v.h[warp][lane][0]);
                if (key >= 0) {
                    const uint16_t* src = v_cache + (size_t) key * kADim + (size_t) warp * 64;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dst[u] = *reinterpret_cast<const uint4*>(src + u * 8);
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int u = 0; u < 8; ++u) dst[u] = z;
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v.c[warp][lane][0]);
                if (key >= 0) {
                    const int8_t* src = v_codes + (size_t) key * kADim + (size_t) warp * 64;
#pragma unroll
                    for (int u = 0; u < 4; ++u) dst[u] = *reinterpret_cast<const uint4*>(src + u * 16);
                    S.vs[warp][lane][0] =
                        __half2float(__ushort_as_half(v_scales[(size_t) key * 8 + (size_t) warp * 2 + 0]));
                    S.vs[warp][lane][1] =
                        __half2float(__ushort_as_half(v_scales[(size_t) key * 8 + (size_t) warp * 2 + 1]));
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int u = 0; u < 4; ++u) dst[u] = z;
                    S.vs[warp][lane][0] = 0.0f;
                    S.vs[warp][lane][1] = 0.0f;
                }
            }
        }

        // Q * K^T for the chunk's two 16-cell tiles; each lane's 8 outputs share one cell (column = col).
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int key = cell_key(c0 + nt * 16 + col);
            if constexpr (!Q8) {
                nemo_wf8 s = nemo_wf8_zero();
                if (key >= 0) {
                    const uint16_t* kp = k_cache + (size_t) key * kADim + (size_t) warp * 64;
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const nemo_wh8 kb =
                            *reinterpret_cast<const nemo_wh8*>(kp + kk * 16 + half * 8);
                        s = nemo_wh8_wmma(qh[kk], kb, s);
                        if constexpr (SPLIT) s = nemo_wh8_wmma(ql[kk], kb, s);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) S.part[warp][half * 8 + i][nt * 16 + col] = s[i];
            } else {
                nemo_wf8 s0 = nemo_wf8_zero(), s1 = nemo_wf8_zero();
                float ksc0 = 0.0f, ksc1 = 0.0f;
                if (key >= 0) {
                    const int8_t* kp = k_codes + (size_t) key * kADim + (size_t) warp * 64;
                    ksc0 = __half2float(__ushort_as_half(k_scales[(size_t) key * 8 + (size_t) warp * 2 + 0]));
                    ksc1 = __half2float(__ushort_as_half(k_scales[(size_t) key * 8 + (size_t) warp * 2 + 1]));
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const uint2 u = *reinterpret_cast<const uint2*>(kp + kk * 16 + half * 8);
                        const nemo_wh8 kb = nemo_i8_to_wh8(u.x, u.y);
                        nemo_wf8& sg = (kk < 2) ? s0 : s1;
                        sg = nemo_wh8_wmma(qh[kk], kb, sg);
                        if constexpr (SPLIT) sg = nemo_wh8_wmma(ql[kk], kb, sg);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    S.part[warp][half * 8 + i][nt * 16 + col] = s0[i] * ksc0 + s1[i] * ksc1;
            }
        }
        __syncthreads();

        // Online softmax over the 32 cells, rows = query heads.
        {
            const int r = tid >> 3;      // head 0..15
            const int sub = tid & 7;     // 4 cells a thread
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                const float v = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = S.valid[c] ? v * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const bool any = mx != -INFINITY;
            const float m_new = any ? fmaxf(m_old, mx) : m_old;
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float pv = (any && x[j] != -INFINITY) ? exp2f(x[j] - m_new) : 0.0f;
                S.p[r][sub * 4 + j] = pv;
                sum += pv;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float alpha = any ? (m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new)) : 0.0f;
                S.alpha[r] = alpha;
                S.lsum[r] = fmaf(S.lsum[r], alpha, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // P * V over this warp's 64 output dims, two 16-cell k-steps.
        const float vdown = Q8 ? 0.0f : (1.0f / 4096.0f);
        float vup = 4096.0f, vd = vdown;
        if constexpr (Q8) {
            float vmax = fmaxf(S.vs[warp][lane][0], S.vs[warp][lane][1]);
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vd = vmax * (1.0f / 16384.0f);
        }
        nemo_wf8 tmp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tmp[j] = nemo_wf8_zero();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 16 + half * 8;
            nemo_wh8 ah0, al0, ah1, al1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = S.p[col][cb + i];
                if constexpr (!Q8) {
                    const float pv = p * 4096.0f;
                    ah0[i] = (_Float16) pv;
                    al0[i] = (_Float16) (pv - (float) ah0[i]);
                } else {
                    const float pv0 = p * (S.vs[warp][cb + i][0] * vup);
                    const float pv1 = p * (S.vs[warp][cb + i][1] * vup);
                    ah0[i] = (_Float16) pv0;
                    al0[i] = (_Float16) (pv0 - (float) ah0[i]);
                    ah1[i] = (_Float16) pv1;
                    al1[i] = (_Float16) (pv1 - (float) ah1[i]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                nemo_wh8 bh;
                const int d = j * 16 + col;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (!Q8)
                        bh[i] = S.v.h[warp][cb + i][d];
                    else
                        bh[i] = (_Float16) S.v.c[warp][cb + i][d];
                }
                const nemo_wh8 a_h = (Q8 && j >= 2) ? ah1 : ah0;
                const nemo_wh8 a_l = (Q8 && j >= 2) ? al1 : al0;
                tmp[j] = nemo_wh8_wmma(a_h, bh, tmp[j]);
                if constexpr (SPLIT) tmp[j] = nemo_wh8_wmma(a_l, bh, tmp[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = half * 8 + i;
                acc[j][i] = fmaf(acc[j][i], S.alpha[r], tmp[j][i] * vd);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = half * 8 + i;
            const float l = S.lsum[r];
            const float v = l > 0.0f ? acc[j][i] / l : 0.0f;
            orow[(size_t) r * kADim + (size_t) warp * 64 + (size_t) j * 16 + col] = v;
        }
    }
#else
    (void) q; (void) k_cache; (void) v_cache; (void) k_codes; (void) k_scales; (void) v_codes; (void) v_scales;
    (void) sel; (void) sel_stride; (void) top_k; (void) dense_rows; (void) pos; (void) rows; (void) scale_log2;
    (void) out;
#endif
}

bool nemo_wmma12_card() {
    static std::atomic<int> cards[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return false;
    }
    int card = cards[dev].load(std::memory_order_relaxed);
    if (!card) {
        cudaDeviceProp prop{};
        const bool gfx12 = cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                           strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        (void) cudaGetLastError();
        card = gfx12 ? 1 : 2;
        cards[dev].store(card, std::memory_order_relaxed);
    }
    return card == 1;
}
#endif  // __HIPCC__

// ---- CUDA SM80+ Tensor Core prompt attention (G=16, HD=256, FP16 and Q8_0 KV) ----
// One CTA (4 warps = 128 threads) computes all 16 query heads of one prompt row against the shared KV head,
// reading each K/V row once into swizzled shared memory via cp.async and running mma.sync.aligned.m16n8k16.
// Handles both dense causal rows (0..pos+qi) and sparse DSA top-k rows (sel[qi * sel_stride + 0..top_k))
// with exact per-tile validity masking via __ballot_sync.
#if !defined(__HIPCC__)
constexpr int kTcHD = 256;
constexpr int kTcTile = 16;
constexpr int kTcThreads = 128;
constexpr int kTcWarps = kTcThreads / 32;
constexpr int kTcG = 16;
constexpr int kTcQRow = kTcHD * 2;
constexpr int kTcF16Row = kTcHD * 2;
constexpr int kTcF16Tile = kTcTile * kTcF16Row;                     // 8192 B
constexpr int kTcKRow = kTcHD;
constexpr int kTcNscQ8 = kTcHD / 32;                                // 8 FP16 scales per 256-dim head (16 B)
constexpr int kTcQ8Tile = kTcTile * kTcKRow + kTcTile * (kTcNscQ8 * 2);   // 4352 B

__device__ __forceinline__ float tc_neg_inf() { return -__int_as_float(0x7f800000); }
__device__ __forceinline__ float tc_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t tc_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint16_t tc_q8_finite_hbits(uint16_t h) { return (h & 0x7c00u) == 0x7c00u ? 0u : h; }
__device__ __forceinline__ __half tc_q8_finite_h(__half h) {
    return __ushort_as_half(tc_q8_finite_hbits(__half_as_ushort(h)));
}
__device__ __forceinline__ float tc_q8_finite_hf(__half h) { return __half2float(tc_q8_finite_h(h)); }
__device__ __forceinline__ int tc_q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}
__device__ __forceinline__ void tc_widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void tc_decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int tc_swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned tc_smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void tc_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void tc_ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void tc_ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void tc_ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void tc_cp_async16_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = tc_smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void tc_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void tc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#endif

template <int KIND>
struct TcAttnSmem {
    static constexpr int STAGE = (KIND == 0) ? kTcF16Tile : kTcQ8Tile;
    static constexpr int PASSES = 2;
    static constexpr int OSTRIDE = (KIND == 1) ? (kTcHD / PASSES + 8) : (kTcHD / PASSES + 16);
    alignas(16) unsigned char q[16 * kTcQRow];
    alignas(16) unsigned char stage[kTcWarps][2][STAGE];
    float qmax[kTcWarps];
    float mw[kTcWarps][16];
    float lw[kTcWarps][16];
};
static_assert(kTcWarps * 16 * TcAttnSmem<0>::OSTRIDE * 4 <= kTcWarps * 2 * TcAttnSmem<0>::STAGE, "nemo fp16 tc merge");
static_assert(kTcWarps * 16 * TcAttnSmem<1>::OSTRIDE * 4 <= kTcWarps * 2 * TcAttnSmem<1>::STAGE, "nemo q8 tc merge");

template <int KIND, bool DENSE>
__global__ void __launch_bounds__(kTcThreads, KIND == 0 ? 1 : 2)
attend_tc_sm80_kernel(const float* __restrict__ q_all, const uint16_t* __restrict__ k_f16,
                      const uint16_t* __restrict__ v_f16, const int8_t* __restrict__ k_q8,
                      const uint16_t* __restrict__ k_sc, const int8_t* __restrict__ v_q8,
                      const uint16_t* __restrict__ v_sc, const int32_t* __restrict__ sel, int sel_stride, int top_k,
                      long long pos0, float scale_log2, float* __restrict__ out_all) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    TcAttnSmem<KIND>& S = *reinterpret_cast<TcAttnSmem<KIND>*>(smem_raw);
    const int qi = (int) blockIdx.x;
    const long long at = pos0 + (long long) qi;
    const float* q = q_all + (size_t) qi * (size_t) (kTcG * kTcHD);
    float* attn = out_all + (size_t) qi * (size_t) (kTcG * kTcHD);
    const int32_t* ids = DENSE ? nullptr : (sel + (size_t) qi * (size_t) sel_stride);
    const int n = DENSE ? (int) (at + 1) : top_k;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Power-of-two query prescale over all 16 heads to keep FP16 MMA clear of overflow/subnormals.
    float qm = 0.0f;
    const float4* const qv = reinterpret_cast<const float4*>(q);
    for (int i = t; i < kTcG * (kTcHD / 4); i += kTcThreads) {
        const float4 v = qv[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    for (int r = warp; r < 16; r += kTcWarps) {
#pragma unroll
        for (int k = 0; k < kTcHD / 32; ++k) {
            const int d = lane + 32 * k;
            const int e = (KIND == 1) ? tc_q_position(d) : d;
            const float v = q[(size_t) r * kTcHD + d] * qup;
            *reinterpret_cast<__half*>(S.q + tc_swz16(r, kTcQRow, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    const int n_tiles = (n > 0) ? ((n + kTcTile - 1) / kTcTile) : 0;
    unsigned char* stg = &S.stage[warp][0][0];

    auto cell_of = [&](int tile) -> long long {
        const int c = tile * kTcTile + (lane & 15);
        if (c >= n) return -1LL;
        if constexpr (DENSE) {
            return (long long) c;
        } else {
            const int key = __ldg(ids + c);
            return (key >= 0 && (long long) key <= at) ? (long long) key : -1LL;
        }
    };

    auto issue_f16 = [&](long long r, const uint16_t* pool, unsigned char* dst) {
#pragma unroll
        for (int row = 0; row < kTcTile; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? ((size_t) rr * kTcHD + (size_t) lane * 8) : 0;
            tc_cp_async16_zfill(dst + tc_swz16(row, kTcF16Row, lane), pool + off, ok);
        }
    };

    auto issue_q8 = [&](long long r, const int8_t* codes, const uint16_t* scales, unsigned char* dst) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? ((size_t) rr * kTcHD + (size_t) c * 16) : 0;
            tc_cp_async16_zfill(dst + tc_swz16(row, kTcKRow, c), codes + off, ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const size_t soff = ok ? ((size_t) r * kTcNscQ8) : 0;
            tc_cp_async16_zfill(dst + kTcTile * kTcKRow + lane * 16, scales + soff, ok);
        }
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = tc_neg_inf(), m1 = tc_neg_inf(), l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + kTcWarps - 1) / kTcWarps : 0;
    constexpr int VOFF = TcAttnSmem<KIND>::STAGE;

    auto issue_k = [&](long long r) {
        if constexpr (KIND == 0) issue_f16(r, k_f16, stg);
        else issue_q8(r, k_q8, k_sc, stg);
    };
    auto issue_v = [&](long long r) {
        if constexpr (KIND == 0) issue_f16(r, v_f16, stg + VOFF);
        else issue_q8(r, v_q8, v_sc, stg + VOFF);
    };

    long long r_cur = my_tiles > 0 ? cell_of(warp) : -1LL;
    long long r_next = my_tiles > 1 ? cell_of(warp + kTcWarps) : -1LL;
    long long r_pref = my_tiles > 2 ? cell_of(warp + 2 * kTcWarps) : -1LL;
    if (my_tiles > 0) issue_k(r_cur);
    tc_cp_async_commit();
    if (my_tiles > 0) issue_v(r_cur);
    tc_cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const unsigned valid_mask = __ballot_sync(0xffffffffu, r_cur >= 0);
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        const __half* ksc = (KIND == 0) ? nullptr : reinterpret_cast<const __half*>(k_s + kTcTile * kTcKRow);
        const __half* vsc = (KIND == 0) ? nullptr : reinterpret_cast<const __half*>(v_s + kTcTile * kTcKRow);

        tc_cp_async_wait<1>();
        __syncwarp();

        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        if constexpr (KIND == 0) {
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < kTcHD / 16; ++kb) {
                uint32_t qa[4], kb_reg[4];
                tc_ldsm_x4(qa, tc_smem_addr(S.q + tc_swz16(a_row, kTcQRow, 2 * kb + (a_mat >> 1))));
                tc_ldsm_x4(kb_reg, tc_smem_addr(k_s + tc_swz16(k_row, kTcF16Row, 2 * kb + k_half)));
                tc_mma16816(score[0], qa, kb_reg);
                tc_mma16816(score[1], qa, kb_reg + 2);
            }
        } else {
#pragma unroll
            for (int g = 0; g < kTcNscQ8; ++g) {
                float acc[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kb = g * 2 + kk;
                    uint32_t qa[4], rb[2], b[2];
                    tc_ldsm_x4(qa, tc_smem_addr(S.q + tc_swz16(a_row, kTcQRow, 2 * kb + (a_mat >> 1))));
                    tc_ldsm_x2(rb, tc_smem_addr(k_s + tc_swz16(lane & 15, kTcKRow, kb)));
                    tc_widen_codes(rb[0], b[0], b[1]);
                    tc_mma16816(acc[0], qa, b);
                    tc_widen_codes(rb[1], b[0], b[1]);
                    tc_mma16816(acc[1], qa, b);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key = nt * 8 + 2 * lid;
                    const float ks0 = tc_q8_finite_hf(ksc[key * kTcNscQ8 + g]);
                    const float ks1 = tc_q8_finite_hf(ksc[(key + 1) * kTcNscQ8 + g]);
                    score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                    score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                    score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                    score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
                }
            }
        }

        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_next);
        tc_cp_async_commit();

        const float NEG = tc_neg_inf();
        float bm0 = NEG, bm1 = NEG;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int idx0 = nt * 8 + 2 * lid;
            const bool ok0 = ((valid_mask >> idx0) & 1u) != 0u;
            const bool ok1 = ((valid_mask >> (idx0 + 1)) & 1u) != 0u;
            score[nt][0] = ok0 ? score[nt][0] * qdown : NEG;
            score[nt][1] = ok1 ? score[nt][1] * qdown : NEG;
            score[nt][2] = ok0 ? score[nt][2] * qdown : NEG;
            score[nt][3] = ok1 ? score[nt][3] * qdown : NEG;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float base0 = nm0 == NEG ? 0.0f : nm0;
        const float base1 = nm1 == NEG ? 0.0f : nm1;
        const float al0 = (m0 == NEG || nm0 == NEG) ? 0.0f : tc_ex2_ftz(m0 - nm0);
        const float al1 = (m1 == NEG || nm1 == NEG) ? 0.0f : tc_ex2_ftz(m1 - nm1);
        m0 = nm0;
        m1 = nm1;

        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = score[nt][0] == NEG ? 0.0f : tc_ex2_ftz(score[nt][0] - base0);
            pr[nt][1] = score[nt][1] == NEG ? 0.0f : tc_ex2_ftz(score[nt][1] - base0);
            pr[nt][2] = score[nt][2] == NEG ? 0.0f : tc_ex2_ftz(score[nt][2] - base1);
            pr[nt][3] = score[nt][3] == NEG ? 0.0f : tc_ex2_ftz(score[nt][3] - base1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == 0) {
            uint32_t pa[4];
            pa[0] = tc_pack_h2(pr[0][0], pr[0][1]);
            pa[1] = tc_pack_h2(pr[0][2], pr[0][3]);
            pa[2] = tc_pack_h2(pr[1][0], pr[1][1]);
            pa[3] = tc_pack_h2(pr[1][2], pr[1][3]);
            tc_cp_async_wait<1>();
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < kTcHD / 8; c += 2) {
                uint32_t r[4];
                tc_ldsm_x4_t(r, tc_smem_addr(v_s + tc_swz16(v_row, kTcF16Row, c + v_half)));
                tc_mma16816(o[c / 2][0], pa, r);
                tc_mma16816(o[c / 2][1], pa, r + 2);
            }
        } else {
            tc_cp_async_wait<1>();
            __syncwarp();
            const __half2* vp = reinterpret_cast<const __half2*>(vsc) + 2 * lane;
            const __half2 p0 = vp[0], p1 = vp[1];
            float vmax = fmaxf(fmaxf(fabsf(tc_q8_finite_hf(__low2half(p0))), fabsf(tc_q8_finite_hf(__high2half(p0)))),
                               fmaxf(fabsf(tc_q8_finite_hf(__low2half(p1))), fabsf(tc_q8_finite_hf(__high2half(p1)))));
            vmax = warp_max(vmax);
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            const float up = ldexpf(1.0f, shift);
            uint32_t pa[4];
            pa[0] = tc_pack_h2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = tc_pack_h2(pr[0][2] * up, pr[0][3] * up);
            pa[2] = tc_pack_h2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = tc_pack_h2(pr[1][2] * up, pr[1][3] * up);
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));

            const int key = 2 * lid;
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                tc_ldsm_x4_t(r, tc_smem_addr(v_s + tc_swz16(v_row, kTcKRow, db + v_mat2)));
                const int g = db >> 1;
                const __half2 s01 = __hmul2(
                    __halves2half2(tc_q8_finite_h(vsc[key * kTcNscQ8 + g]), tc_q8_finite_h(vsc[(key + 1) * kTcNscQ8 + g])),
                    down);
                const __half2 s89 = __hmul2(__halves2half2(tc_q8_finite_h(vsc[(key + 8) * kTcNscQ8 + g]),
                                                           tc_q8_finite_h(vsc[(key + 9) * kTcNscQ8 + g])),
                                            down);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    tc_decode_v_pair(r[2 * h], s01, e0, o0);
                    tc_decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    tc_mma16816(o[db + h][0], pa, be);
                    tc_mma16816(o[db + h][1], pa, bo);
                }
            }
        }

        __syncwarp();
        if (j + 1 < my_tiles) issue_v(r_next);
        tc_cp_async_commit();
        r_cur = r_next;
        r_next = (j + 2 < my_tiles) ? r_pref : -1LL;
        r_pref = (j + 3 < my_tiles) ? cell_of(warp + (j + 3) * kTcWarps) : -1LL;
    }
    tc_cp_async_wait<0>();

    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    const float NEG_M = tc_neg_inf();
    float M0 = NEG_M, M1 = NEG_M;
#pragma unroll
    for (int w = 0; w < kTcWarps; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG_M || M0 == NEG_M) ? 0.0f : tc_ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG_M || M1 == NEG_M) ? 0.0f : tc_ex2_ftz(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = TcAttnSmem<KIND>::PASSES;
    constexpr int OSTRIDE = TcAttnSmem<KIND>::OSTRIDE;
    constexpr int PD = kTcHD / PASSES;
    constexpr int PB = 16 / PASSES;
    const int total_i = kTcG * (PD / 4);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
            float* r0 = mrg + ((size_t) warp * kTcG + gid) * OSTRIDE;
            float* r1 = mrg + ((size_t) warp * kTcG + gid + 8) * OSTRIDE;
            if constexpr (KIND == 0) {
                const int dl = 16 * bi + 2 * lid;
                *reinterpret_cast<float2*>(r0 + dl) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                *reinterpret_cast<float2*>(r0 + dl + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                *reinterpret_cast<float2*>(r1 + dl) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                *reinterpret_cast<float2*>(r1 + dl + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
            } else {
                const int dl = 16 * bi + 4 * lid;
                *reinterpret_cast<float4*>(r0 + dl) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                *reinterpret_cast<float4*>(r1 + dl) =
                    make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
            }
        }
        __syncthreads();
        for (int i = t; i < total_i; i += kTcThreads) {
            const int r = i / (PD / 4);
            const int dl = (i % (PD / 4)) * 4;
            const int d = pass * PD + dl;
            float Mr = NEG_M;
#pragma unroll
            for (int w = 0; w < kTcWarps; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < kTcWarps; ++w) {
                const float mw = S.mw[w][r];
                L += (mw == NEG_M || Mr == NEG_M) ? 0.0f : S.lw[w][r] * tc_ex2_ftz(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * kTcG + r) * OSTRIDE + dl);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            *reinterpret_cast<float4*>(attn + (size_t) r * kTcHD + d) =
                make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
        }
    }
#else
    (void) q_all; (void) k_f16; (void) v_f16; (void) k_q8; (void) k_sc; (void) v_q8; (void) v_sc;
    (void) sel; (void) sel_stride; (void) top_k; (void) pos0; (void) scale_log2; (void) out_all;
#endif
}

bool nemo_tc_attn_ready(bool q8) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> state[64] = {};   // 0=uninit, 1=none, 2=q8 only, 3=fp16+q8
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0, max_smem = 0;
        const bool ok_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess;
        if (!ok_attr || major < 8) {
            (void) cudaGetLastError();
            st = 1;
        } else {
            int next_st = 1;
            if (max_smem >= (int) sizeof(TcAttnSmem<1>)) {
                const cudaError_t e1 = cudaFuncSetAttribute(
                    attend_tc_sm80_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TcAttnSmem<1>));
                const cudaError_t e2 = cudaFuncSetAttribute(
                    attend_tc_sm80_kernel<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TcAttnSmem<1>));
                if (e1 == cudaSuccess && e2 == cudaSuccess) next_st = 2;
                else (void) cudaGetLastError();
            }
            if (next_st == 2 && max_smem >= (int) sizeof(TcAttnSmem<0>)) {
                const cudaError_t e3 = cudaFuncSetAttribute(
                    attend_tc_sm80_kernel<0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TcAttnSmem<0>));
                const cudaError_t e4 = cudaFuncSetAttribute(
                    attend_tc_sm80_kernel<0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TcAttnSmem<0>));
                if (e3 == cudaSuccess && e4 == cudaSuccess) next_st = 3;
                else (void) cudaGetLastError();
            }
            st = next_st;
        }
        state[dev].store(st, std::memory_order_release);
    }
    return q8 ? (st >= 2) : (st >= 3);
}

inline bool ptr_a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
#endif  // !__HIPCC__

// Top-k routing of a prompt chunk's rows, as Nemochonk::route() does it on the CPU: one warp a row, each lane
// holding n_expert / 32 logits.  probs = sigmoid(logits), a pick is the largest probs + bias (the smaller expert id
// on ties, as the CPU's ascending scan with a strict compare gives), and a pick's weight is its unpicked prob,
// normalized over the picks and scaled.
__global__ void moe_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                 int32_t* __restrict__ ids, float* __restrict__ ws, int rows, int n_expert,
                                 int n_used, float min_sum, float w_scale, int norm) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    constexpr int kMaxPer = 16;   // n_expert <= 512
    const int per = n_expert >> 5;
    float p[kMaxPer], pick[kMaxPer];
    const float* lr = logits + (size_t) row * n_expert;
    for (int j = 0; j < per; ++j) {
        const int e = lane + j * 32;
        p[j] = 1.0f / (1.0f + expf(-lr[e]));
        pick[j] = p[j] + (bias ? bias[e] : 0.0f);
    }
    float sum = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float best = -INFINITY;
        int besti = -1;
        for (int j = 0; j < per; ++j)
            if (pick[j] > best) {
                best = pick[j];
                besti = lane + j * 32;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o, kWarp);
            const int oi = __shfl_xor_sync(0xffffffffu, besti, o, kWarp);
            if (ov > best || (ov == best && oi < besti)) {
                best = ov;
                besti = oi;
            }
        }
        float mine = 0.0f;
        for (int j = 0; j < per; ++j)
            if (lane + j * 32 == besti) mine = p[j];
        const float pw = __shfl_sync(0xffffffffu, mine, besti & 31, kWarp);
        if (lane == (besti & 31))
            for (int j = 0; j < per; ++j)
                if (lane + j * 32 == besti) pick[j] = -INFINITY;
        sum += pw;
        if (lane == 0) {
            ids[(size_t) row * n_used + k] = besti;
            ws[(size_t) row * n_used + k] = pw;
        }
    }
    if (lane == 0) {
        const float denom = norm ? fmaxf(sum, min_sum) : 1.0f;
        for (int k = 0; k < n_used; ++k) {
            float w = ws[(size_t) row * n_used + k] / denom;
            if (w_scale != 0.0f) w *= w_scale;
            ws[(size_t) row * n_used + k] = w;
        }
    }
}

constexpr int kIdxTile = 32;

// One warp computes the combined 4-head score of keys from a shared 32-key tile: 4 groups of 8 lanes hold the four
// heads, each lane 16 of the 128 values, so all 32 lanes are busy (the generic kernel leaves 28 of 32 lanes idle).
__device__ __forceinline__ float idx4_key_dot(const float* __restrict__ q, float wh, const float4* __restrict__ key,
                                              int sub) {
    float d = 0.0f;
    const float4 a0 = key[0], a1 = key[1], a2 = key[2], a3 = key[3];
    d = q[0] * a0.x;  d += q[1] * a0.y;  d += q[2] * a0.z;  d += q[3] * a0.w;
    d += q[4] * a1.x; d += q[5] * a1.y; d += q[6] * a1.z; d += q[7] * a1.w;
    d += q[8] * a2.x; d += q[9] * a2.y; d += q[10] * a2.z; d += q[11] * a2.w;
    d += q[12] * a3.x; d += q[13] * a3.y; d += q[14] * a3.z; d += q[15] * a3.w;
    d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
    float v = sub == 0 ? fmaxf(d, 0.0f) * wh : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 16, kWarp);
    v += __shfl_xor_sync(0xffffffffu, v, 8, kWarp);
    v += __shfl_xor_sync(0xffffffffu, v, 4, kWarp);
    v += __shfl_xor_sync(0xffffffffu, v, 2, kWarp);
    v += __shfl_xor_sync(0xffffffffu, v, 1, kWarp);
    return v;
}

__device__ __forceinline__ void idx4_load_tile(float4* __restrict__ tile, const uint16_t* __restrict__ keys, int p0,
                                               int cnt, int tid, int stride) {
    const uint2* k2 = reinterpret_cast<const uint2*>(keys);
    for (int i = tid; i < cnt * 32; i += stride) {
        const uint2 v = k2[(size_t) p0 * 32 + (size_t) i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        tile[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void idx_score4_prompt_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score,
                                         int score_stride, int rows, long long pos, float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;
    const int tok = (int) blockIdx.y * warps + warp;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int max_end = (int) (pos + rows);
    const int n = max_end - p0;
    if (n <= 0) return;
    const int cnt = n < kIdxTile ? n : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    if (tok >= rows) return;
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + ((size_t) tok * 4 + (size_t) grp) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[(size_t) tok * 4 + (size_t) grp] * wscale;
    const int n_pool = (int) (pos + tok + 1) - p0;
    if (n_pool <= 0) return;
    float* out = score + (size_t) tok * (size_t) score_stride + p0;
    int j = 0;
    const int lim = n_pool < cnt ? n_pool : cnt;
    for (; j + 1 < lim; j += 2) {
        const float4* k0 = tile + j * 32 + sub * 4;
        const float4* k1 = tile + (j + 1) * 32 + sub * 4;
        const float s0 = idx4_key_dot(qr, wh, k0, sub);
        const float s1 = idx4_key_dot(qr, wh, k1, sub);
        if (lane == 0) {
            out[j] = s0;
            out[j + 1] = s1;
        }
    }
    if (j < lim) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) out[j] = s;
    }
}

__global__ void idx_score4_decode_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score, long long pos,
                                         float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int remaining = (int) (pos + 1) - p0;
    if (remaining <= 0) return;
    const int cnt = remaining < kIdxTile ? remaining : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + (size_t) grp * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[grp] * wscale;
    for (int j = warp; j < cnt; j += 8) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) score[p0 + j] = s;
    }
}

// RDNA4 (gfx12) WMMA prompt indexer scorer: score[t, j] = sum_h relu(q[t,h,:] . keys[j,:]) * w[t,h] * wscale.
// One block handles 16 query rows and 4 warps x 4 iterations x 16 = 256 keys.  Queries are split into FP16 hi+lo
// pairs in shared memory (22 mantissa bits against the scalar FP32 path) and keys are FP16 as stored.  A tile is
// keys (rows), B tile is the 16 queries (columns); the gfx12 WMMA output lane l holds query l%16 and key rows
// l/16 * 8 + i, the same layout as the Qwen4 gfx12 scorer in src/kernels/cuda/qsa_select.cu.
constexpr int kIdxWqs = 136;   // 272 bytes a row, 16-byte aligned and padded
constexpr int kIdxWiter = 4;
__global__ void __launch_bounds__(128) idx_score4_wmma12_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys,
    float* __restrict__ score, int score_stride, int rows, long long pos, float wscale) {
#if defined(NEMO_WMMA12) && NEMO_WMMA12
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int q0 = (int) blockIdx.y * 16;
    const int nq = rows - q0 < 16 ? rows - q0 : 16;
    const int n_pool = (int) (pos + rows);
    if (nq <= 0 || n_pool <= 0) return;
    const long long last_causal = pos + q0 + nq - 1;
    const long long b_first = (long long) blockIdx.x * kIdxWiter * 64;
    if (b_first > last_causal) return;

    __shared__ __align__(16) _Float16 sq_hi[4][16][kIdxWqs];
    __shared__ __align__(16) _Float16 sq_lo[4][16][kIdxWqs];
    __shared__ float s_part[4];

    // Power-of-two query scale so the FP16 hi/lo split keeps its full mantissa whatever the query magnitude.
    float lm = 0.0f;
    for (int i = t; i < 16 * 4 * 128; i += 128) {
        const int qr = i >> 9, rem = i & 511, h = rem >> 7, d = rem & 127;
        if (qr < nq) {
            const float v = q[((size_t) (q0 + qr) * 4 + (size_t) h) * 128 + (size_t) d];
            lm = fmaxf(lm, fabsf(v));
        }
    }
    lm = warp_max(lm);
    if (lane == 0) s_part[warp] = lm;
    __syncthreads();
    const float qmax = fmaxf(fmaxf(s_part[0], s_part[1]), fmaxf(s_part[2], s_part[3]));
    int qe = 0;
    if (qmax > 0.0f) frexpf(qmax, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(1.0f, qe - 14);
    for (int i = t; i < 16 * 4 * 128; i += 128) {
        const int qr = i >> 9, rem = i & 511, h = rem >> 7, d = rem & 127;
        const float v = qr < nq ? q[((size_t) (q0 + qr) * 4 + (size_t) h) * 128 + (size_t) d] * qup : 0.0f;
        const _Float16 hi = (_Float16) v;
        sq_hi[h][qr][d] = hi;
        sq_lo[h][qr][d] = (_Float16) (v - (float) hi);
    }
    __syncthreads();

    const int qi = q0 + l16;
    float wq[4] = {0.f, 0.f, 0.f, 0.f};
    if (qi < rows)
        for (int h = 0; h < 4; ++h) wq[h] = w[(size_t) qi * 4 + (size_t) h] * wscale;

    for (int it = 0; it < kIdxWiter; ++it) {
        const long long b0 = (((long long) blockIdx.x * kIdxWiter + it) * 4 + warp) * 16;
        if (b0 >= n_pool) break;
        if (b0 > last_causal) continue;
        const long long key_row = b0 + l16;
        const bool kv = key_row < n_pool;
        const uint16_t* krow = keys + (size_t) (kv ? key_row : 0) * 128;
        nemo_wf8 acc[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[h] = nemo_wf8_zero();
#pragma unroll 2
        for (int kk = 0; kk < 8; ++kk) {
            const int koff = kk * 16 + g * 8;
            const nemo_wh8 a = kv ? *reinterpret_cast<const nemo_wh8*>(krow + koff) : nemo_wh8_zero();
            for (int h = 0; h < 4; ++h) {
                const nemo_wh8 bh = *reinterpret_cast<const nemo_wh8*>(&sq_hi[h][l16][koff]);
                const nemo_wh8 bl = *reinterpret_cast<const nemo_wh8*>(&sq_lo[h][l16][koff]);
                acc[h] = nemo_wh8_wmma(a, bh, acc[h]);
                acc[h] = nemo_wh8_wmma(a, bl, acc[h]);
            }
        }
        if (qi < rows) {
            const long long caus = pos + qi;
            float* out = score + (size_t) qi * (size_t) score_stride;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const long long b = b0 + g * 8 + i;
                if (b >= n_pool || b > caus) continue;
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float d = acc[h][i];
                    s += (d > 0.0f ? d : 0.0f) * wq[h];
                }
                out[b] = s * qdown;
            }
        }
    }
#else
    (void) q; (void) w; (void) keys; (void) score; (void) score_stride; (void) rows; (void) pos; (void) wscale;
#endif
}

__global__ void idx_score_f16_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                     const uint16_t* __restrict__ keys, float* __restrict__ score, int score_stride,
                                     int dim, int n_head, long long pos, int rows, float wscale) {
    const int tok = (int) blockIdx.y;
    const int p = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tok >= rows) return;
    const int n_pool = (int) (pos + tok + 1);
    if (p >= n_pool) return;
    const __half* kp = reinterpret_cast<const __half*>(keys + (size_t) p * (size_t) dim);
    float s = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float* qr = q + ((size_t) tok * n_head + (size_t) h) * (size_t) dim;
        float d = 0.0f;
        for (int j = 0; j < dim; j += 8) {
            float kf[8];
            load_half8(kp + j, kf);
#pragma unroll
            for (int u = 0; u < 8 && j + u < dim; ++u) d += qr[j + u] * kf[u];
        }
        s += fmaxf(d, 0.0f) * w[(size_t) tok * n_head + (size_t) h] * wscale;
    }
    score[(size_t) tok * (size_t) score_stride + (size_t) p] = s;
}

__global__ void i8_quantize_q8_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                     long long rows, int K, uint8_t* __restrict__ q, float* __restrict__ d) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (long long) ids[row] : row) * ld;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float v = src[(size_t) b * 32 + (size_t) lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, kWarp));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void sqrelu_i8_quantize_q8_kernel(const float* __restrict__ x, long long rows, int K,
                                             uint8_t* __restrict__ q, float* __restrict__ d, float limit) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + row * (long long) K;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float xi = src[(size_t) b * 32 + (size_t) lane];
        const float t = tanhf(xi / limit);
        const float z = t > 0.0f ? t * limit : 0.0f;
        const float v = z * z;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, kWarp));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void gqa_reduce_kernel(const float* __restrict__ delta, const int32_t* __restrict__ tok_off,
                                  const int32_t* __restrict__ idx, const float* __restrict__ w, int n_tokens,
                                  int latent, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int b = tok_off[t], e = tok_off[t + 1];
    if (b >= e) return;
    for (int d = (int) threadIdx.x; d < latent; d += (int) blockDim.x) {
        float s = 0.0f;
        for (int i = b; i < e; ++i) s += w[i] * delta[(size_t) idx[i] * (size_t) latent + (size_t) d];
        out[(size_t) t * (size_t) latent + (size_t) d] += s;
    }
}

__global__ void win_moe_combine_kernel(const float* __restrict__ gpu_out, const int32_t* __restrict__ tok_off,
                                       const float* __restrict__ w, int t_first, int n_chunk_tokens, int slot_base,
                                       int latent, float* __restrict__ out) {
    const int lt = (int) blockIdx.x;
    if (lt >= n_chunk_tokens) return;
    const int gt = t_first + lt;
    const int b = tok_off[gt], e = tok_off[gt + 1];
    float* dst = out + (size_t) gt * (size_t) latent;
    for (int d = (int) threadIdx.x; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int i = b; i < e; ++i)
            acc += w[i] * gpu_out[(size_t) (i - slot_base) * (size_t) latent + (size_t) d];
        dst[d] = acc;
    }
}


// ---- decode fusions -------------------------------------------------------
__global__ void gdp_conv3_silu_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                      const float* __restrict__ vx, float* __restrict__ qs,
                                      float* __restrict__ ks, float* __restrict__ vs,
                                      const float* __restrict__ qw, const float* __restrict__ kw,
                                      const float* __restrict__ vw, float* __restrict__ qo,
                                      float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const float *x, *w;
    float *st, *out;
    int ch;
    if (c < qch) {
        ch = c;
        x = qx + c;
        st = qs + (size_t) c * 3;
        w = qw + (size_t) c * 4;
        out = qo + c;
    } else if (c < qch + kch) {
        ch = c - qch;
        x = kx + ch;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko + ch;
    } else if (c < qch + kch + vch) {
        ch = c - qch - kch;
        x = vx + ch;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo + ch;
    } else {
        return;
    }
    (void) ch;
    const float s0 = st[0], s1 = st[1], s2 = st[2], v = *x;
    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + v * w[3];
    st[0] = s1;
    st[1] = s2;
    st[2] = v;
    *out = y * (1.0f / (1.0f + expf(-y)));
}

__global__ void gdp_conv3_silu_rows_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                           const float* __restrict__ vx, float* __restrict__ qs,
                                           float* __restrict__ ks, float* __restrict__ vs,
                                           const float* __restrict__ qw, const float* __restrict__ kw,
                                           const float* __restrict__ vw, float* __restrict__ qo,
                                           float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch,
                                           int rows, bool ro_mode) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const float *x, *w;
    float *st, *out;
    int ch_stride;
    if (c < qch) {
        const int ch = c;
        x = qx + ch;
        st = qs + (size_t) ch * 3;
        w = qw + (size_t) ch * 4;
        out = qo ? (qo + ch) : nullptr;
        ch_stride = qch;
    } else if (c < qch + kch) {
        const int ch = c - qch;
        x = kx + ch;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko ? (ko + ch) : nullptr;
        ch_stride = kch;
    } else if (c < qch + kch + vch) {
        const int ch = c - qch - kch;
        x = vx + ch;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo ? (vo + ch) : nullptr;
        ch_stride = vch;
    } else {
        return;
    }
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int row = 0; row < rows; ++row) {
        const size_t at = (size_t) row * (size_t) ch_stride;
        const float v = x[at];
        if (out) {
            const float y = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
            out[at] = y * (1.0f / (1.0f + expf(-y)));
        }
        s0 = s1;
        s1 = s2;
        s2 = v;
    }
    if (!ro_mode) {
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
    }
}

__global__ void l2_norm_qk_kernel(float* __restrict__ q, float* __restrict__ k, int q_rows, int width, float eps,
                                  float q_scale, float k_scale) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_q = row < q_rows;
    float* p = is_q ? q + (size_t) row * width : k + (size_t) (row - q_rows) * width;
    const float extra_scale = is_q ? q_scale : k_scale;
    float v = 0.0f;
    for (int i = tid; i < width; i += (int) blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += (int) blockDim.x) p[i] *= scale;
}

__global__ void gdp_gate_norm_q8_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                        const float* __restrict__ norm_w, float* __restrict__ y,
                                        void* __restrict__ y_q8, int rows, int heads, int v_dim, float eps) {
    const int row = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    extern __shared__ float sh_g[];   // v_dim values of this head, for the Q8_1 image
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        const float val = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
        y[base + (size_t) i] = val;
        sh_g[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = v_dim / 32;
    for (int b = warp; b < nb; b += nw) {
        const float val = sh_g[b * 32 + lane];
        // q81_store expects the global index of the 32-value block in the output vector
        const int idx = (row * heads + h) * v_dim + b * 32 + lane;
        q81_store(val, idx, y_q8);
    }
}

__global__ void sqrelu_q8_kernel(const float* __restrict__ x, void* __restrict__ x_q8, int n, float limit) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    const float t = tanhf(xi / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    q81_store(z * z, i, x_q8);
}

struct DecodeMoeWeights {
    float w[16];
};

__global__ void decode_moe_combine_norm_f32_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                   const float* __restrict__ cpu_out,
                                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                                   int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) out[d] = sh_x[d] * scale * norm_w[d];
}

__global__ void decode_moe_combine_norm_q8_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                  const float* __restrict__ cpu_out,
                                                  const float* __restrict__ norm_w, void* __restrict__ out_q8,
                                                  int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) sh_x[d] = sh_x[d] * scale * norm_w[d];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = latent / 32;
    for (int b = warp; b < nb; b += nw) {
        const int i = b * 32 + lane;
        q81_store(sh_x[i], i, out_q8);
    }
}

__global__ void store_f16_3_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ ik, uint16_t* __restrict__ kc,
                                   uint16_t* __restrict__ vc, uint16_t* __restrict__ ic, int kv_dim, int idx_dim,
                                   long long pos) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int n0 = kv_dim, n1 = 2 * kv_dim, n2 = 2 * kv_dim + idx_dim;
    if (i < n0) kc[(size_t) pos * kv_dim + i] = __half_as_ushort(__float2half(k[i]));
    else if (i < n1) vc[(size_t) pos * kv_dim + (i - n0)] = __half_as_ushort(__float2half(v[i - n0]));
    else if (i < n2) ic[(size_t) pos * idx_dim + (i - n1)] = __half_as_ushort(__float2half(ik[i - n1]));
}

__global__ void layer_norm_q8_decode_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, float* __restrict__ y, void* __restrict__ y_q8,
                                            int n, float eps) {
    __shared__ float part[kWarp];
    extern __shared__ float sh_l[];
    const int tid = (int) threadIdx.x;
    float s = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) s += x[i];
    const float mean = block_sum_n(s, part) / (float) n;
    float v = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    const float scale = 1.0f / sqrtf(block_sum_n(v, part) / (float) n + eps);
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float val = (x[i] - mean) * scale * w[i] + b[i];
        y[i] = val;
        sh_l[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = n / 32;
    for (int blk = warp; blk < nb; blk += nw) {
        const int i = blk * 32 + lane;
        q81_store(sh_l[i], i, y_q8);
    }
}


struct DecQ80Block {
    __half d;
    int8_t qs[32];
};
struct DecQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(DecQ80Block) == 34 && sizeof(DecQ81Block) == 36, "Q8_0/Q8_1 block sizes");

__device__ __forceinline__ int warp_sum_i32(int x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ int load_i32_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32];
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

// Helper: quantize one 32-value block held by a warp from xi, writing Q81BlockM at index block (shared or global
// pointer is fine since the pointer is typed).
__device__ __forceinline__ void q81_store_warp_typed(float xi, int lane, DecQ81Block* y, int block) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y[block].qs[lane] = q;
    if (lane == 0) y[block].ds = strata::kernels::q8_1_ds(d, sum);
}

__global__ void decode_router_latent_kernel(const float* __restrict__ gate_f32,
                                            const DecQ80Block* __restrict__ latent_q8,
                                            const float* __restrict__ shortcut,
                                            const DecQ81Block* __restrict__ shortcut_q8, float* __restrict__ out,
                                            int n_embd, int n_expert, int latent) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (row < n_expert) {
        const float4* wr = reinterpret_cast<const float4*>(gate_f32 + (size_t) row * (size_t) n_embd);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut);
        const int nv = n_embd / 4;
        float acc = 0.0f;
        for (int i = tid; i < nv; i += (int) blockDim.x) {
            const float4 w = wr[i], x = x4[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
        __shared__ float part[32];
        acc = block_sum_n(acc, part);
        if (tid == 0) out[row] = acc;
    } else {
        const int lr = row - n_expert;
        const int nb = n_embd / 32;
        const DecQ80Block* wrow = latent_q8 + (size_t) lr * (size_t) nb;
        const int kqs = 2 * (tid & 3);
        const int kbx0 = tid >> 2;
        const int step = (int) blockDim.x / 4;
        float acc = 0.0f;
        for (int b = kbx0; b < nb; b += step) {
            const int w0 = load_i32_b2(wrow[b].qs, kqs);
            const int w1 = load_i32_b2(wrow[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(shortcut_q8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wrow[b].d) * __low2float(shortcut_q8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        __shared__ float wsum[8];
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) wsum[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const int nw = (int) (blockDim.x >> 5);
            float s = 0.0f;
            for (int i = 0; i < nw; ++i) s += wsum[i];
            out[row] = s;
        }
    }
}

__global__ void decode_moe_combine_latent_hc3_kernel(
    const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc, const float* __restrict__ cpu_out,
    const float* __restrict__ norm_w, const DecQ80Block* __restrict__ latent_w, float* __restrict__ r,
    const float* __restrict__ fo, const float* __restrict__ mix, const float* __restrict__ wmix, int n_embd,
    int latent, float eps) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += nthreads) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sx[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float sc = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += nthreads) sx[d] = sx[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float u = fo[row] + acc * 1.0f;
            float* p = r + (size_t) row;
            const float r0v = p[0], r1v = p[n_embd], r2v = p[2 * n_embd];
            p[0] = mix[0] * r0v + mix[1] * r1v + mix[2] * r2v + wmix[0] * u;
            p[n_embd] = mix[3] * r0v + mix[4] * r1v + mix[5] * r2v + wmix[1] * u;
            p[2 * n_embd] = mix[6] * r0v + mix[7] * r1v + mix[8] * r2v + wmix[2] * u;
        }
    }
}

}  // namespace

void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0) return;
    gdp_conv3_silu_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels);
    check_launch("gdp_conv3_silu_decode");
}

void gdp_conv3_silu_rows(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                         float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                         float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, int rows,
                         bool ro_mode, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0 || rows <= 0) return;
    gdp_conv3_silu_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels, rows, ro_mode);
    check_launch("gdp_conv3_silu_rows");
}

void l2_norm_qk_decode(float* q, float* k, int q_rows, int k_rows, int width, float eps, float q_scale, float k_scale,
                       void* stream) {
    if (q_rows + k_rows <= 0) return;
    l2_norm_qk_kernel<<<q_rows + k_rows, 128, 0, (cudaStream_t) stream>>>(q, k, q_rows, width, eps, q_scale, k_scale);
    check_launch("l2_norm_qk_decode");
}

void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows,
                      int heads, int v_dim, float eps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_q8_kernel<<<grid, 128, (size_t) v_dim * sizeof(float), (cudaStream_t) stream>>>(
        o, gate, ssm_norm, y, y_q8, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm_q8");
}

void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_q8_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, x_q8, n, limit);
    check_launch("sqrelu_q8_1");
}

void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm_q8: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_q8_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out_q8, latent, eps);
    check_launch("decode_moe_combine_norm_q8");
}

void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                             const float* norm_w, float* out, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_f32_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out, latent, eps);
    check_launch("decode_moe_combine_norm");
}

bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo,
                                   const float* mix, const float* wmix, void* q8_scratch, int n_embd, int latent,
                                   float eps, void* stream) {
    (void) q8_scratch;
    if (n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0 || nc > 16)
        return false;
    if (!gpu_out || !weights || !norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    DecodeMoeWeights w{};
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    const int blocks = std::min(64, std::max(1, n_embd / 32));
    decode_moe_combine_latent_hc3_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, (const DecQ80Block*) latent_up_w, r, fo, mix, wmix, n_embd, latent, eps);
    check_launch("decode_moe_combine_latent_hc3");
    return true;
}

bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut,
                          const void* shortcut_q8, float* out, int n_embd, int n_expert, int latent, void* stream) {
    if (!gate_f32 || !latent_q8 || !shortcut || !shortcut_q8 || !out || n_embd <= 0 || (n_embd % 32) != 0 ||
        n_expert <= 0 || latent <= 0)
        return false;
    const int blocks = n_expert + latent;
    decode_router_latent_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        (const float*) gate_f32, (const DecQ80Block*) latent_q8, shortcut, (const DecQ81Block*) shortcut_q8, out,
        n_embd, n_expert, latent);
    check_launch("decode_router_latent");
    return true;
}

void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream) {
    const int total = 2 * kv_dim + idx_dim;
    if (total <= 0) return;
    store_f16_3_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(k, v, idx_k, k_cache, v_cache,
                                                                              idx_keys, kv_dim, idx_dim,
                                                                              (long long) pos);
    check_launch("store_f16_3_decode");
}

void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream) {
    if (n <= 0) return;
    const size_t smem = (size_t) n * sizeof(float);
    if (smem > 32768u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
        static std::atomic<size_t> configured_smem[64] = {};
        if (smem > configured_smem[dev].load(std::memory_order_acquire)) {
            const cudaError_t e =
                cudaFuncSetAttribute(layer_norm_q8_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("nemochonk layer_norm_q8_decode: shared memory: ") +
                                         cudaGetErrorString(e));
            size_t prev = configured_smem[dev].load(std::memory_order_relaxed);
            while (prev < smem && !configured_smem[dev].compare_exchange_weak(prev, smem, std::memory_order_release)) {}
        }
    }
    layer_norm_q8_decode_kernel<<<1, 128, smem, (cudaStream_t) stream>>>(x, w, b, y, y_q8, n, eps);
    check_launch("layer_norm_q8_decode");
}

void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream,
                  void* xq_short) {
    if (rows <= 0) return;
    const int threads = sum_threads_n(n_embd);
    if (shortcut && wm) {
        hc3_pre_norm_kernel<true><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, wm, moe_norm, xn,
                                                                              shortcut, xq, xq_short, n_embd, rows,
                                                                              eps);
    } else {
        hc3_pre_norm_kernel<false><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, nullptr, nullptr,
                                                                               xn, nullptr, xq, nullptr, n_embd, rows,
                                                                               eps);
    }
    check_launch("hc3_pre_norm");
}

void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    hc3_write_ffn_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(
        r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, n_embd, rows, eps);
    check_launch("hc3_write_ffn_norm");
}

void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream) {
    if (rows <= 0) return;
    hc3_head_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(r, w_head_read, out_norm, h,
                                                                                   n_embd, rows, eps);
    check_launch("hc3_head_norm");
}

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_sum_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, w, cur, n_embd, rows);
    check_launch("hc3_sum");
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, mix, w, update, extra, n_embd, rows);
    check_launch("hc3_write");
}

void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_clamp_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n, limit);
    check_launch("sqrelu_clamp");
}

void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream) {
    if (rows <= 0) return;
    l2_norm_rows_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(x, width, eps, extra_scale);
    check_launch("l2_norm_rows");
}

void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream,
                    float* snap, size_t snap_stride, unsigned snaps, bool ro_mode) {
    (void) eps;
    const int nw = 8;
    const int cols_per_head = (v_dim + nw * 2 - 1) / (nw * 2);
    const unsigned blocks = (unsigned) (heads * cols_per_head);
#if !defined(__HIPCC__)
    static const bool gdp_f4_on = [] {
        const char* v = std::getenv("STRATA_NEMO_GDP_F4");
        return !(v && v[0] == '0');
    }();
    const bool write_out = (out != nullptr && q_norm != nullptr);
    if (gdp_f4_on && rows >= 1 && !snap && dim == 128 && r == 3 &&
        (((uintptr_t) state | (uintptr_t) k_norm | (write_out ? (uintptr_t) q_norm : 0u)) & 15u) == 0u) {
        if (ro_mode) {
            if (write_out)
                gdp_recurrence_f4_kernel<true, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, v_dim);
            else
                gdp_recurrence_f4_kernel<true, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, v_dim);
        } else {
            if (write_out)
                gdp_recurrence_f4_kernel<false, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, v_dim);
            else
                gdp_recurrence_f4_kernel<false, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                    q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, v_dim);
        }
        check_launch("gdp_recurrence_f4");
        return;
    }
#endif
    const size_t sh = (size_t) 2 * (size_t) dim * sizeof(float);
    if (dim == 32) gdp_recurrence_kernel<1><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, snap, snap_stride, snaps, ro_mode);
    else if (dim == 64) gdp_recurrence_kernel<2><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, snap, snap_stride, snaps, ro_mode);
    else if (dim == 128) gdp_recurrence_kernel<4><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, snap, snap_stride, snaps, ro_mode);
    else if (dim == 256) gdp_recurrence_kernel<8><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, snap, snap_stride, snaps, ro_mode);
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
    check_launch("gdp_recurrence");
}

void idx_score_f16(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const unsigned blocks = (unsigned) ((n_pool + 255) / 256);
    const dim3 grid(blocks, (unsigned) rows);
    idx_score_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, w, keys, score, score_stride, dim, n_head,
                                                                  (long long) pos, rows, wscale);
    check_launch("idx_score_f16");
}

void idx_score4_wmma12(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride,
                       int rows, int64_t pos, float wscale, void* stream) {
#if defined(__HIPCC__)
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const dim3 grid((unsigned) ((n_pool + kIdxWiter * 64 - 1) / (kIdxWiter * 64)), (unsigned) ((rows + 15) / 16));
    idx_score4_wmma12_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, w, keys, score, score_stride, rows,
                                                                       (long long) pos, wscale);
    check_launch("idx_score4 wmma12");
#else
    (void) q; (void) w; (void) keys; (void) score; (void) score_stride; (void) rows; (void) pos; (void) wscale;
    (void) stream;
    throw std::runtime_error("nemochonk idx_score4_wmma12: RDNA4 WMMA only");
#endif
}

void idx_score4(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    static const bool idx_wmma = [] {
        const char* v = std::getenv("STRATA_NEMO_IDX_WMMA");
        return v && v[0] == '1';
    }();
#if defined(__HIPCC__)
    if (idx_wmma && rows >= 16 && nemo_wmma12_card()) {
        idx_score4_wmma12(q, w, keys, score, score_stride, rows, pos, wscale, stream);
        return;
    }
#endif
    if (rows == 1) {
        const unsigned blocks = (unsigned) ((n_pool + kIdxTile - 1) / kIdxTile);
        idx_score4_decode_kernel<<<blocks, 256, 0, s>>>(q, w, keys, score, (long long) pos, wscale);
        check_launch("idx_score4 decode");
        return;
    }
    int warps = rows < 16 ? rows : 16;
    const dim3 grid((unsigned) ((n_pool + kIdxTile - 1) / kIdxTile), (unsigned) ((rows + warps - 1) / warps));
    idx_score4_prompt_kernel<<<grid, (unsigned) warps * 32, 0, s>>>(q, w, keys, score, score_stride, rows,
                                                                   (long long) pos, wscale);
    check_launch("idx_score4 prompt");
}

void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, ids, ld, rows, K, q, d);
    check_launch("i8_quantize_q8");
}

void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    sqrelu_i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, K, q, d, limit);
    check_launch("sqrelu_i8_quantize_q8");
}

void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens,
                int latent, float* out, void* stream) {
    if (n_tokens <= 0) return;
    gqa_reduce_kernel<<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(delta, tok_off, idx, w, n_tokens,
                                                                             latent, out);
    check_launch("gqa_reduce");
}

void win_moe_combine(const float* gpu_out, const int32_t* tok_off, const float* w, int t_first, int n_chunk_tokens,
                     int slot_base, int latent, float* out, void* stream) {
    if (n_chunk_tokens <= 0) return;
    win_moe_combine_kernel<<<(unsigned) n_chunk_tokens, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, tok_off, w, t_first, n_chunk_tokens, slot_base, latent, out);
    check_launch("win_moe_combine");
}

void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o, gate, ssm_norm, y, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm");
}

void attend_configure() {
#if !defined(__HIPCC__)
    (void) nemo_tc_attn_ready(false);
#endif
}

void attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            float* partial, void* stream, const int8_t* k_codes, const uint16_t* k_scales, const int8_t* v_codes,
            const uint16_t* v_scales) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("nemochonk attend: head_dim over 256");
    const cudaStream_t s = (cudaStream_t) stream;
    const long long at = (long long) pos;
#if !defined(__HIPCC__)
    static const int tc_mode = [] {
        const char* v = std::getenv("STRATA_NEMO_ATTN_WMMA");
        if (!v || !*v) return 1;
        if (v[0] == '0') return 0;
        const int m = std::atoi(v);
        return m > 0 ? m : 1;
    }();
    const int tc_min_rows = tc_mode >= 2 ? 1 : 64;
    if (tc_mode > 0 && rows >= tc_min_rows && n_head == kTcG && head_dim == kTcHD && ptr_a16(q) && ptr_a16(out)) {
        const bool q8 = k_codes != nullptr;
        const bool kv_ok = q8 ? (k_scales && v_codes && v_scales && ptr_a16(k_codes) && ptr_a16(k_scales) &&
                                 ptr_a16(v_codes) && ptr_a16(v_scales))
                              : (k_cache && v_cache && ptr_a16(k_cache) && ptr_a16(v_cache));
        if (kv_ok && nemo_tc_attn_ready(q8)) {
            const float scale_log2 = scale * 1.4426950408889634f;
            const size_t smem = q8 ? sizeof(TcAttnSmem<1>) : sizeof(TcAttnSmem<0>);
            const int d_rows = std::max(0, std::min(rows, dense_rows));
            const int s_rows = rows - d_rows;
            if (d_rows > 0) {
                if (q8)
                    attend_tc_sm80_kernel<1, true><<<(unsigned) d_rows, kTcThreads, smem, s>>>(
                        q, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel, sel_stride, top_k, at,
                        scale_log2, out);
                else
                    attend_tc_sm80_kernel<0, true><<<(unsigned) d_rows, kTcThreads, smem, s>>>(
                        q, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel, sel_stride, top_k, at,
                        scale_log2, out);
            }
            if (s_rows > 0) {
                const size_t qoff = (size_t) d_rows * (size_t) (kTcG * kTcHD);
                const int32_t* sel_s = sel ? (sel + (size_t) d_rows * (size_t) sel_stride) : nullptr;
                if (q8)
                    attend_tc_sm80_kernel<1, false><<<(unsigned) s_rows, kTcThreads, smem, s>>>(
                        q + qoff, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel_s, sel_stride, top_k,
                        at + d_rows, scale_log2, out + qoff);
                else
                    attend_tc_sm80_kernel<0, false><<<(unsigned) s_rows, kTcThreads, smem, s>>>(
                        q + qoff, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel_s, sel_stride, top_k,
                        at + d_rows, scale_log2, out + qoff);
            }
            check_launch("attend tc sm80");
            return;
        }
    }
#endif
#if defined(__HIPCC__)
    // Opt-in RDNA4 WMMA prompt attention (one block a query row, 16 heads x 256 values, one KV head per tile).
    // The default remains the scalar path so existing answers stay bit-identical until this path is measured.
    const char* wmma_env = std::getenv("STRATA_NEMO_ATTN_WMMA");
    const bool wmma_on = wmma_env != nullptr && wmma_env[0] == '1';
    if (wmma_on && rows >= 64 && n_head == kAG && head_dim == kADim && nemo_wmma12_card() &&
        (k_codes == nullptr || (k_scales != nullptr && v_codes != nullptr && v_scales != nullptr))) {
        const bool q8 = k_codes != nullptr;
        const float scale_log2 = scale * 1.4426950408889634f;
        const dim3 grid((unsigned) rows);
        if (!q8)
            attend_wmma12_kernel<false, true><<<grid, kAThreads, 0, s>>>(
                q, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel, sel_stride, top_k, dense_rows, at, rows,
                scale_log2, out);
        else
            attend_wmma12_kernel<true, true><<<grid, kAThreads, 0, s>>>(
                q, k_cache, v_cache, k_codes, k_scales, v_codes, v_scales, sel, sel_stride, top_k, dense_rows, at, rows,
                scale_log2, out);
        check_launch("attend wmma12");
        return;
    }
#endif
    static const bool split_on = [] {
        const char* v = std::getenv("STRATA_NEMO_ATTN_SPLIT");
        return !(v && v[0] == '0');
    }();
    if (rows == 1 && head_dim == 256 && partial != nullptr && split_on) {
        const bool dense = dense_rows > 0;
        const int n_keys = dense ? (int) (pos + 1) : top_k;
        const int splits = std::max(1, std::min(kAttSplits, (n_keys + 63) / 64));
        const int per = (n_keys + splits - 1) / splits;
        float* pm = partial;
        float* pl = pm + (size_t) n_head * splits;
        float* pacc = pl + (size_t) n_head * splits;
        dim3 grid((unsigned) n_head, (unsigned) splits);
        attend_split_kernel<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, n_keys, dense ? 1 : 0, at, n_head, scale,
                                                   splits, per, pm, pl, pacc, k_codes, k_scales, v_codes, v_scales);
        check_launch("attend split");
        attend_split_combine_kernel<<<(unsigned) n_head, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, out);
        check_launch("attend combine");
        return;
    }
    dim3 grid((unsigned) n_head, (unsigned) rows);
    if (head_dim == 256) {
        if (dense_rows >= rows)
            attend_kernel_dense<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                       head_dim, scale, out, k_codes, k_scales, v_codes, v_scales);
        else if (dense_rows == 0)
            attend_kernel_sparse<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                        head_dim, scale, out, k_codes, k_scales, v_codes, v_scales);
        else {
            // Mixed dense/sparse rows: dispatch each row subset separately.
            if (dense_rows > 0) {
                dim3 gd((unsigned) n_head, (unsigned) dense_rows);
                attend_kernel_dense<<<gd, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, dense_rows,
                                                         n_head, head_dim, scale, out, k_codes, k_scales, v_codes,
                                                         v_scales);
            }
            const int sparse_rows = rows - dense_rows;
            if (sparse_rows > 0) {
                dim3 gs((unsigned) n_head, (unsigned) sparse_rows);
                attend_kernel_sparse<<<gs, kWarp, 0, s>>>(
                    q + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim, k_cache, v_cache,
                    sel + (size_t) dense_rows * (size_t) sel_stride, sel_stride, top_k, at + dense_rows, sparse_rows,
                    n_head, head_dim, scale, out + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim, k_codes,
                    k_scales, v_codes, v_scales);
            }
        }
    } else {
        attend_kernel_generic<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, dense_rows, at,
                                                     rows, n_head, head_dim, scale, out, k_codes, k_scales, v_codes,
                                                     v_scales);
    }
    check_launch("attend");
}

void moe_route(const float* logits, const float* bias, int32_t* ids, float* ws, int rows, int n_expert, int n_used,
               float min_sum, float w_scale, int norm, void* stream) {
    if (rows <= 0) return;
    if (n_expert % 32 != 0 || n_expert > 512) throw std::runtime_error("nemochonk moe_route: n_expert must be 32..512");
    const int warps = 8;
    moe_route_kernel<<<(unsigned) ((rows + warps - 1) / warps), warps * kWarp, 0, (cudaStream_t) stream>>>(
        logits, bias, ids, ws, rows, n_expert, n_used, min_sum, w_scale, norm);
    check_launch("moe_route");
}

}  // namespace strata::poly::nemochonk
