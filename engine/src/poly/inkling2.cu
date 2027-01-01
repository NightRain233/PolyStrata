// src/poly/inkling2.cu - core Inkling 2 layer kernels (norm, mix, conv, gate, qkv, clip, defer, control3, situ).
// Attention kernels live in inkling2_attend.cu; DSpark/DFlash2 drafter kernels live in inkling2_draft.cu.
// The reference for the math is llama.cpp's inkling2 graph (src/models/inkling2.cpp, inkling2-loop.cpp).
//
// A token (or a token's head) a block, sums in a fixed order so that a token comes out the same in any company.
// q81_div(): a block's scale divided as native_mmvq.cu's --use_fast_math division does it (q8_1_finite.hpp)
#include "inkling2_internal.cuh"

namespace strata::poly {
using namespace ink_detail;
namespace {

constexpr int kQueries = 4;
constexpr int kMixThreads = 1024;
constexpr int kMixSums = 1 + kQueries;   // a state's sum of squares, and its product with each query

struct MixArgs {
    const float* s[InkStates::kMax];
    int n;
    const float* query;
    int nq;
    float* out[kQueries];
    const float* norm_w;   // with norm_out: out[0]'s rms_norm()
    float* norm_out;
    float eps;
    QB* q8;     // and the norm quantized (one row)
    int ffn;    // the norm is native_add_rms_norm_q8_1()'s
};

// A token a block.  A thread has every kMixThreads-th value of the row and reads each query's and each state's
// once: the states' squares and their products with the queries are summed over the warp, then over the warps in
// their order.
__device__ __forceinline__ void mix_row(const MixArgs& a, int n_embd) {
    __shared__ float part[InkStates::kMax * kMixSums][kMixThreads / WARP];
    __shared__ float whole[InkStates::kMax * kMixSums];
    __shared__ float coef[InkStates::kMax * kQueries];
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sum[InkStates::kMax][kMixSums];
#pragma unroll
    for (int s = 0; s < InkStates::kMax; ++s) {
#pragma unroll
        for (int k = 0; k < kMixSums; ++k) sum[s][k] = 0.0f;
    }
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float q[kQueries];
#pragma unroll
        for (int j = 0; j < kQueries; ++j) q[j] = j < a.nq ? a.query[size_t(j) * n_embd + i] : 0.0f;
#pragma unroll
        for (int s = 0; s < InkStates::kMax; ++s) {
            if (s < a.n) {
                const float v = a.s[s][row + i];
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < kQueries; ++j) sum[s][1 + j] += v * q[j];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < InkStates::kMax; ++s) {
#pragma unroll
        for (int k = 0; k < kMixSums; ++k) {
            if (s < a.n && k <= a.nq) {
                const float w = warp_sum(sum[s][k]);
                if (lane == 0) part[s * kMixSums + k][warp] = w;
            }
        }
    }
    __syncthreads();
    if (tid < a.n * kMixSums && tid % kMixSums <= a.nq) {
        float t = 0.0f;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) t += part[tid][w];
        whole[tid] = t;
    }
    __syncthreads();
    if (tid < a.nq) {
        const int j = tid;
        const float sc = 1.0f / sqrtf((float) n_embd);
        float v[InkStates::kMax], inv[InkStates::kMax];
        float m = -INFINITY;
        for (int s = 0; s < a.n; ++s) {
            inv[s] = 1.0f / sqrtf(whole[s * kMixSums] / (float) n_embd + 1e-6f);
            v[s] = whole[s * kMixSums + 1 + j] * inv[s] * sc;
            m = fmaxf(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < a.n; ++s) {
            v[s] = expf(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < a.n; ++s) coef[s * kQueries + j] = v[s] / total * inv[s];
    }
    __syncthreads();
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float x[InkStates::kMax];
#pragma unroll
        for (int s = 0; s < InkStates::kMax; ++s) x[s] = s < a.n ? a.s[s][row + i] : 0.0f;
#pragma unroll
        for (int j = 0; j < kQueries; ++j) {
            if (j < a.nq) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < InkStates::kMax; ++s) {
                    if (s < a.n) acc += coef[s * kQueries + j] * x[s];
                }
                a.out[j][row + i] = acc;
            }
        }
    }
    if (a.norm_out && a.ffn) {
        __shared__ float fpart[kMixThreads / WARP];
        add_rms_q8(a.out[0] + row, a.norm_w, a.norm_out + row, a.q8 + size_t(blockIdx.x) * (n_embd / 32), n_embd,
                   a.eps, fpart);
    } else if (a.norm_out) {   // rms_norm_kernel's arithmetic, a thread over the values it wrote
        __shared__ float npart[kMixThreads / WARP];
        float ss = 0.0f;
        for (int i = tid; i < n_embd; i += blockDim.x) {
            const float v = a.out[0][row + i];
            ss += v * v;
        }
        ss = block_sum(ss, npart);
        const float scale = 1.0f / sqrtf(ss / float(n_embd) + a.eps);
        for (int i = tid; i < n_embd; i += blockDim.x) {
            const float v = a.out[0][row + i];
            const float y = a.norm_w ? v * scale * a.norm_w[i] : v * scale;
            a.norm_out[row + i] = y;
            if (a.q8) q8_put(a.q8 + size_t(blockIdx.x) * (n_embd / 32), i, y);
        }
    }
}

constexpr int kMixHeld = 3;   // the values of a row a thread of mix_held() holds: rows of up to 3 * kMixThreads

// mix_held()'s reduction, softmax, output writes and optional norm/q8, shared by mix_held, ink_conv_mix,
// ink_conv_mix_rows and ink_moe_conv_mix.  Every sum is mix_row()'s, term for term and in its order.
template <int NS, int NQ>
__device__ __forceinline__ void mix_finish_held(const MixArgs& a, const float (&x)[kMixHeld][NS],
                                                float (&sum)[NS][1 + NQ], int n_embd) {
    __shared__ float part[InkStates::kMax * kMixSums][kMixThreads / WARP];
    __shared__ float whole[InkStates::kMax * kMixSums];
    __shared__ float coef[InkStates::kMax * kQueries];
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int k = 0; k <= NQ; ++k) {
            const float w = warp_sum(sum[s][k]);
            if (lane == 0) part[s * kMixSums + k][warp] = w;
        }
    }
    __syncthreads();
    if (tid < NS * kMixSums && tid % kMixSums <= NQ) {
        float t = 0.0f;
        for (int w = 0; w < kMixThreads / WARP; ++w) t += part[tid][w];
        whole[tid] = t;
    }
    __syncthreads();
    if (tid < NQ) {
        const int j = tid;
        const float sc = 1.0f / sqrtf((float) n_embd);
        float v[NS], inv[NS];
        float m = -INFINITY;
        for (int s = 0; s < NS; ++s) {
            inv[s] = 1.0f / sqrtf(whole[s * kMixSums] / (float) n_embd + 1e-6f);
            v[s] = whole[s * kMixSums + 1 + j] * inv[s] * sc;
            m = fmaxf(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < NS; ++s) {
            v[s] = expf(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < NS; ++s) coef[s * kQueries + j] = v[s] / total * inv[s];
    }
    __syncthreads();
    float out0[kMixHeld];
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < NS; ++s) acc += coef[s * kQueries + j] * x[h][s];
                a.out[j][row + i] = acc;
                if (j == 0) out0[h] = acc;
            }
        }
    }
    if (!a.norm_out) return;
    __shared__ float npart[kMixThreads / WARP];
    if (a.ffn) {   // add_rms_q8()'s arithmetic on the values written
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < kMixHeld; ++h)
            if (tid + h * kMixThreads < n_embd) ss = __fmaf_rn(out0[h], out0[h], ss);
        ss = warp_sum(ss);
        if (lane == 0) npart[warp] = ss;
        __syncthreads();
        float total = 0.0f;
        for (int k = 0; k < kMixThreads / WARP; ++k) total = __fadd_rn(total, npart[k]);
        const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(n_embd)), a.eps)));
        QB* q = a.q8 + size_t(blockIdx.x) * (n_embd / 32);
#pragma unroll
        for (int h = 0; h < kMixHeld; ++h) {
            const int i = tid + h * kMixThreads;
            if (i < n_embd) {
                const float xi = __fmul_rn(__fmul_rn(out0[h], scale), a.norm_w[i]);
                a.norm_out[row + i] = xi;
                q8_put(q, i, xi);
            }
        }
        return;
    }
    // rms_norm_kernel's arithmetic, a thread over the values it wrote
    float ss = 0.0f;
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h)
        if (tid + h * kMixThreads < n_embd) ss += out0[h] * out0[h];
    ss = block_sum(ss, npart);
    const float scale = 1.0f / sqrtf(ss / float(n_embd) + a.eps);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            const float v = out0[h];
            const float y = a.norm_w ? v * scale * a.norm_w[i] : v * scale;
            a.norm_out[row + i] = y;
            if (a.q8) q8_put(a.q8 + size_t(blockIdx.x) * (n_embd / 32), i, y);
        }
    }
}

// mix_row() for NS states and NQ queries, a row of up to kMixHeld * kMixThreads values: a thread keeps the states'
// values it reads, and the outputs it writes, for what comes after (the outputs and the norm) instead of reading
// them again.  Every sum is mix_row()'s, term for term and in its order.
template <int NS, int NQ>
__device__ __forceinline__ void mix_held(const MixArgs& a, int n_embd) {
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x;
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    }
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            float q[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) q[j] = a.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = a.s[s][row + i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * q[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(a, x, sum, n_embd);
}

// mix_held() where it takes the row, else mix_row()
template <int NS, int NQ>
__device__ __forceinline__ void mix_any(const MixArgs& a, int n_embd) {
    if (n_embd <= kMixHeld * kMixThreads) mix_held<NS, NQ>(a, n_embd);
    else mix_row(a, n_embd);
}

template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_mix_kernel(MixArgs a, int n_embd) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    mix_any<NS, NQ>(a, n_embd);
}

constexpr int kMixJobs = 12;
struct MixMany {
    MixArgs j[kMixJobs];
};

// blockIdx.y the job
template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_mix_many_kernel(MixMany m, int n_embd) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    mix_any<NS, NQ>(m.j[blockIdx.y], n_embd);
}

// kernel<NS, NQ> for a call's n states and nq queries
template <template <int, int> class K, class... Args>
void launch_mix(int n, int nq, dim3 grid, cudaStream_t s, Args... args) {
    const auto go = [&](auto ns_c) {
        constexpr int NS = decltype(ns_c)::value;
        switch (nq) {
            case 1: K<NS, 1>::launch(grid, s, args...); break;
            case 2: K<NS, 2>::launch(grid, s, args...); break;
            case 3: K<NS, 3>::launch(grid, s, args...); break;
            default: K<NS, 4>::launch(grid, s, args...); break;
        }
    };
    switch (n) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        default: go(std::integral_constant<int, 6>{}); break;
    }
}

template <int NS, int NQ>
struct MixOne {
    static void launch(dim3 grid, cudaStream_t s, const MixArgs& a, int n_embd) {
        launch_pdl(ink_mix_kernel<NS, NQ>, dim3(grid), dim3(kMixThreads), 0, s, a, n_embd);
    }
};

template <int NS, int NQ>
struct MixJobs {
    static void launch(dim3 grid, cudaStream_t s, const MixMany& m, int n_embd) {
        launch_pdl(ink_mix_many_kernel<NS, NQ>, dim3(grid), dim3(kMixThreads), 0, s, m, n_embd);
    }
};

constexpr int kSet = 3;   // the controllers one launch takes

struct CatNormSet {
    const float* cur[kSet];
    const float* msg[kSet];
    float* out[kSet];
};

constexpr int kCatThreads = 256;   // ink_cat_norm_kernel's block

// Thread tid's shares of the squares of a row of cur and of msg, in ink_cat_norm_kernel's block: every
// kCatThreads-th value from tid.
__device__ __forceinline__ void cat_squares(const float* cur, const float* msg, int n_embd,
                                            int tid, float& a, float& b) {
    a = 0.0f, b = 0.0f;
    for (int i = tid; i < n_embd; i += kCatThreads) {
        a += cur[i] * cur[i];
        b += msg[i] * msg[i];
    }
}

__device__ __forceinline__ float cat_scale(float sum, int n_embd) { return 1.0f / sqrtf(sum / (float) n_embd + 1e-6f); }

// A token's pair a block, blockIdx.y the pair.
__global__ void ink_cat_norm_kernel(CatNormSet s, int n_embd) {
    __shared__ float part[kCatThreads / WARP];
    const float* __restrict__ cur = s.cur[blockIdx.y];
    const float* __restrict__ msg = s.msg[blockIdx.y];
    float* __restrict__ out = s.out[blockIdx.y];
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x;
    float a, b;
    cat_squares(cur + row, msg + row, n_embd, tid, a, b);
    const float ia = cat_scale(block_sum(a, part), n_embd);
    const float ib = cat_scale(block_sum(b, part), n_embd);
    float* o = out + 2 * row;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        o[i] = cur[row + i] * ia;
        o[n_embd + i] = msg[row + i] * ib;
    }
}

struct CtrlDown {
    const float* cur[kSet];
    const float* msg[kSet];
    const void* w[kSet];   // [2 * n_embd] an output, F32 or BF16
    float* y[kSet];
};

constexpr int kDownThreads = 512;   // ink_ctrl_down_kernel's block: half of gemv_set_kernel's

// ink_cat_norm_kernel and then gemv_set_kernel's product with the controller's down matrix in one launch: output o
// of controller j (blockIdx.x = j * rank + o) of token blockIdx.y.  Its first kCatThreads threads make the two norms
// as ink_cat_norm_kernel's block does, and the product takes each normed value as that kernel writes it.  The
// product is gemv_set_kernel's block of 1024 threads (2 * n_embd values) in kDownThreads: thread t has the sums of
// its threads t and t + 512, warps w and w + 16, and the 32 warps' sums are added in their order.  The same bits,
// and with half the threads a block, a launch's 3 * 64 blocks are one wave on the card.
template <typename W>
__global__ void __launch_bounds__(kDownThreads) ink_ctrl_down_kernel(CtrlDown d, int n_embd, int rank) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float pa[kCatThreads / WARP], pb[kCatThreads / WARP], part[32];
    const int j = blockIdx.x / rank, o = blockIdx.x % rank, tid = threadIdx.x;
    const size_t row = size_t(blockIdx.y) * n_embd;
    const float* cur = d.cur[j] + row;
    const float* msg = d.msg[j] + row;
    if (tid < kCatThreads) {
        float a, b;
        cat_squares(cur, msg, n_embd, tid, a, b);
        a = warp_sum(a);
        b = warp_sum(b);
        if ((tid & 31) == 0) pa[tid >> 5] = a, pb[tid >> 5] = b;
    }
    __syncthreads();
    float sa = 0.0f, sb = 0.0f;
    for (int k = 0; k < kCatThreads / WARP; ++k) sa += pa[k];
    for (int k = 0; k < kCatThreads / WARP; ++k) sb += pb[k];
    const float ia = cat_scale(sa, n_embd), ib = cat_scale(sb, n_embd);
    const W* __restrict__ wr = static_cast<const W*>(d.w[j]) + size_t(o) * 2 * n_embd;
    const int n_in = 2 * n_embd;
    float acc0 = 0.0f, acc1 = 0.0f;   // gemv_set_kernel's threads tid and tid + kDownThreads
    for (int i = tid; i < n_in; i += 2 * kDownThreads) {
        const float x0 = i < n_embd ? cur[i] * ia : msg[i - n_embd] * ib;
        acc0 += wval(wr, i) * x0;
        const int i1 = i + kDownThreads;
        if (i1 < n_in) {
            const float x1 = i1 < n_embd ? cur[i1] * ia : msg[i1 - n_embd] * ib;
            acc1 += wval(wr, i1) * x1;
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if ((tid & 31) == 0) part[tid >> 5] = acc0, part[(tid >> 5) + kDownThreads / WARP] = acc1;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < 2 * kDownThreads / WARP; ++k) sum += part[k];
        d.y[j][size_t(blockIdx.y) * rank + o] = sum;
    }
}

#if !defined(__HIPCC__)
// Multi-row (2..8) templated ink_ctrl_down_kernel: reads each down-matrix weight ONCE across ROWS tokens with zero
// stack spills (compile-time ROWS unroll), keeping the exact norm/dot/reduction order per row (0 ULP).
template <typename W, int ROWS>
__global__ void __launch_bounds__(kDownThreads) ink_ctrl_down_rows_kernel(CtrlDown d, int n_embd, int rank) {
    pdl_trigger();
    pdl_wait();
    __shared__ float pa[kCatThreads / WARP], pb[kCatThreads / WARP], part[32];
    __shared__ float sia[ROWS], sib[ROWS];
    const int j = blockIdx.x / rank, o = blockIdx.x % rank, tid = threadIdx.x;
    const float* __restrict__ cur_base = j == 0 ? d.cur[0] : (j == 1 ? d.cur[1] : d.cur[2]);
    const float* __restrict__ msg_base = j == 0 ? d.msg[0] : (j == 1 ? d.msg[1] : d.msg[2]);
    const W* __restrict__ wr =
        static_cast<const W*>(j == 0 ? d.w[0] : (j == 1 ? d.w[1] : d.w[2])) + size_t(o) * 2 * n_embd;
    float* __restrict__ y_base = j == 0 ? d.y[0] : (j == 1 ? d.y[1] : d.y[2]);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (tid < kCatThreads) {
            const size_t roff = size_t(r) * n_embd;
            float a, b;
            cat_squares(cur_base + roff, msg_base + roff, n_embd, tid, a, b);
            a = warp_sum(a);
            b = warp_sum(b);
            if ((tid & 31) == 0) pa[tid >> 5] = a, pb[tid >> 5] = b;
        }
        __syncthreads();
        if (tid == 0) {
            float sa = 0.0f, sb = 0.0f;
            for (int k = 0; k < kCatThreads / WARP; ++k) sa += pa[k];
            for (int k = 0; k < kCatThreads / WARP; ++k) sb += pb[k];
            sia[r] = cat_scale(sa, n_embd);
            sib[r] = cat_scale(sb, n_embd);
        }
        __syncthreads();
    }
    const int n_in = 2 * n_embd;
    float acc0[ROWS], acc1[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc0[r] = 0.0f, acc1[r] = 0.0f;
    for (int i = tid; i < n_in; i += 2 * kDownThreads) {
        const float w0 = wval(wr, i);
        if (i < n_embd) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc0[r] += w0 * (cur_base[size_t(r) * n_embd + i] * sia[r]);
        } else {
            const int im = i - n_embd;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc0[r] += w0 * (msg_base[size_t(r) * n_embd + im] * sib[r]);
        }
        const int i1 = i + kDownThreads;
        if (i1 < n_in) {
            const float w1 = wval(wr, i1);
            if (i1 < n_embd) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) acc1[r] += w1 * (cur_base[size_t(r) * n_embd + i1] * sia[r]);
            } else {
                const int im1 = i1 - n_embd;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) acc1[r] += w1 * (msg_base[size_t(r) * n_embd + im1] * sib[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float a0 = warp_sum(acc0[r]);
        const float a1 = warp_sum(acc1[r]);
        if ((tid & 31) == 0) part[tid >> 5] = a0, part[(tid >> 5) + kDownThreads / WARP] = a1;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int k = 0; k < 2 * kDownThreads / WARP; ++k) sum += part[k];
            y_base[size_t(r) * rank + o] = sum;
        }
        __syncthreads();
    }
}
#endif

// STRATA_INK_FAST_CTRL=1 (opt-in, other bits): ink_ctrl_down_kernel in one pass over cur and msg.  An output's block
// of kFastDownThreads takes, in one read of the two rows, the down row's products with cur and with msg and the two
// rows' squares, and scales the products by the norms after the sums: down . [cur * ia, msg * ib] as
// (down_l . cur) * ia + (down_r . msg) * ib.  The same values up to rounding (where the norm's scale is applied, and
// the sums' order); half the threads of a block, and cur and msg are read once a block instead of twice.  From our
// earlier Inkling engine's ctrl_down_kernel (PR 200), written anew on this kernel's arguments.
constexpr int kFastDownThreads = 256;
template <typename W>
__global__ void __launch_bounds__(kFastDownThreads) ink_ctrl_down_fast_kernel(CtrlDown d, int n_embd, int rank) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[kFastDownThreads / WARP][4];
    const int j = blockIdx.x / rank, o = blockIdx.x % rank, tid = threadIdx.x;
    const size_t row = size_t(blockIdx.y) * n_embd;
    const float* __restrict__ cur = d.cur[j] + row;
    const float* __restrict__ msg = d.msg[j] + row;
    const W* __restrict__ wl = static_cast<const W*>(d.w[j]) + size_t(o) * 2 * n_embd;
    const W* __restrict__ wr = wl + n_embd;
    float dl = 0.0f, dr = 0.0f, cc = 0.0f, mm = 0.0f;
    for (int i = tid; i < n_embd; i += kFastDownThreads) {
        const float c = cur[i], m = msg[i];
        dl += wval(wl, i) * c;
        dr += wval(wr, i) * m;
        cc += c * c;
        mm += m * m;
    }
    dl = warp_sum(dl), dr = warp_sum(dr), cc = warp_sum(cc), mm = warp_sum(mm);
    if ((tid & 31) == 0) part[tid >> 5][0] = dl, part[tid >> 5][1] = dr, part[tid >> 5][2] = cc, part[tid >> 5][3] = mm;
    __syncthreads();
    if (tid == 0) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < kFastDownThreads / WARP; ++w)
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] += part[w][k];
        d.y[j][size_t(blockIdx.y) * rank + o] = v[0] * cat_scale(v[2], n_embd) + v[1] * cat_scale(v[3], n_embd);
    }
}

int g_fast_ctrl = -1;   // -1: STRATA_INK_FAST_CTRL decides (ink_set_fast_ctrl() for the kernel test)
bool fast_ctrl_on() {
#if defined(__HIPCC__)
    return false;   // CUDA only: not measured on AMD cards yet
#else
    if (g_fast_ctrl < 0) {
        g_fast_ctrl = env::env_flag_default("STRATA_INK_FAST_CTRL", false, env::BoolParse::OneFirst) ? 1 : 0;
    }
    return g_fast_ctrl == 1;
#endif
}

struct GateSet {
    const float* cur[kSet];
    const float* msg[kSet];
    const float* gain[kSet];
    const float* forget[kSet];
    float* out[kSet];
    int count;
};

// A value a thread, of every controller of the set: all its cur are read before an out is written.
__global__ void ink_gate_kernel(GateSet s, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c[kSet];
#pragma unroll
    for (int j = 0; j < kSet; ++j)
        if (j < s.count) c[j] = s.cur[j][i];
#pragma unroll
    for (int j = 0; j < kSet; ++j)
        if (j < s.count) s.out[j][i] = c[j] - tanhf(s.forget[j][i]) * c[j] + tanhf(s.gain[j][i]) * s.msg[j][i];
}

// Token t's convolved value of channel c (ink_conv()).
__device__ __forceinline__ float conv_value(const float* x, const float* state, const float* __restrict__ w,
                                            const float* dyn, int channels,
                                            int heads, int taps, int t, int c, float norm) {
    float past[8];   // past[k]: the input k tokens back
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(taps - 1 + u) * channels + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[size_t(c) * taps + j];
    if (dyn) {
        const int head = c / (channels / heads);
        const float* d = dyn + (size_t(t) * heads + head) * taps;
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

// Channel c's state after a call of `rows` tokens: the last taps - 1 inputs, oldest first.
__device__ __forceinline__ void conv_state_at(const float* x, float* state, int channels, int taps,
                                              int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        state[size_t(k) * channels + c] =
            u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// Channel c's state after the first `rows` tokens of a call (conv_state_at()'s), from the state before the call into
// out, which may be elsewhere.
__device__ __forceinline__ void conv_state_into(const float* x, const float* state, float* out, int channels, int taps,
                                                int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        out[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// One head's clip (ink_clip()), the whole block taking part; p is the token's position.
__device__ __forceinline__ void clip_head(float* v, const float* __restrict__ sc, float thr, int dim, float alpha,
                                          float floor_, long long p, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    const float tot = block_sum(ss, part);
    float f = fminf(thr / (sqrtf(tot) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * logf(fmaxf(1.0f, (float) (p + 1) / floor_));
    for (int i = tid; i < dim; i += blockDim.x) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

// One head's RMS (ink_head_rms()), the whole block taking part.
__device__ __forceinline__ void rms_head(float* v, int dim, float eps, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += v[i] * v[i];
    const float f = 1.0f / sqrtf(block_sum(ss, part) / (float) dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) v[i] *= f;
}

__global__ void ink_conv_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                const float* __restrict__ w, const float* __restrict__ dyn, float* __restrict__ out,
                                int channels, int heads, int taps, int rows, float norm) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * channels) return;
    const int t = (int) (idx / channels), c = (int) (idx % channels);
    out[idx] = conv_value(x, state, w, dyn, channels, heads, taps, t, c, norm);
}

// A channel a thread: the state after each token of the call that bits names (bit t: after token t), the j-th such
// state at snap + j * stride.  Before ink_conv_state_kernel, which overwrites the state.
__global__ void ink_conv_snaps_kernel(const float* x, const float* state, float* snap, size_t stride, unsigned bits,
                                      int channels, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int j = 0;
    for (unsigned b = bits; b; b &= b - 1, ++j)
        conv_state_into(x, state, snap + size_t(j) * stride, channels, taps, __ffs(b), c);
}

// A channel a thread, a call of a few tokens, job blockIdx.y: what ink_conv_kernel, ink_conv_snaps_kernel and
// ink_conv_state_kernel do in turn, then the stream's update ink_conv_add_kernel makes, the same bits in one launch
__global__ void ink_conv_few_kernel(InkConv j0, InkConv j1, size_t stride, unsigned bits, int channels, int heads,
                                    int taps, int rows) {
    const InkConv& j = blockIdx.y ? j1 : j0;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int t = 0; t < rows; ++t) {
        const size_t i = size_t(t) * channels + c;
        const float y = conv_value(j.x, j.state, j.w, j.dyn, channels, heads, taps, t, c, j.norm);
        j.out[i] = y;
        if (!j.acc) continue;
        if (j.mode == 0) {
            j.acc[i] = j.acc[i] + y * j.a;
        } else {
            if (j.mode == 1) j.keep[i] = j.acc[i];
            j.acc[i] = y;
        }
    }
    int k = 0;
    if (j.snap)
        for (unsigned b = bits; b; b &= b - 1, ++k)
            conv_state_into(j.x, j.state, j.snap + size_t(k) * stride, channels, taps, __ffs(b), c);
    conv_state_at(j.x, j.state, channels, taps, rows, c);
}

// a channel a thread
__global__ void ink_conv_state_kernel(const float* __restrict__ x, float* state, int channels, int taps, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_state_at(x, state, channels, taps, rows, c);
}

// a token's head a block
__global__ void ink_clip_kernel(float* x, const float* __restrict__ scale, float thr, int dim, int heads,
                                long long pos, float alpha, float floor_, const long long* __restrict__ at) {
    __shared__ float part[128 / WARP];
    const int row = blockIdx.x / heads, head = blockIdx.x % heads;
    clip_head(x + (size_t(row) * heads + head) * dim, scale ? scale + size_t(head) * dim : nullptr, thr, dim, alpha,
              floor_, at ? at[2 * row] : pos + row, part);
}

// ink_clip() and ink_head_rms() of InkClips' four jobs in one launch, a block a token's head as each of them
template <int KV>
__global__ void ink_clips_kernel(InkClips c) {
    __shared__ float part[128 / WARP];
    int b = blockIdx.x, j = 0;
    while (j < 3 && b >= c.rows * c.heads[j]) b -= c.rows * c.heads[j++];
    const int row = b / c.heads[j], head = b % c.heads[j];
    float* v = c.x[j] + (size_t(row) * c.heads[j] + head) * c.dim[j];
    if (c.rms[j]) rms_head(v, c.dim[j], c.eps, part);
    else
        clip_head(v, c.scale[j] ? c.scale[j] + size_t(head) * c.dim[j] : nullptr, c.thr[j], c.dim[j], c.alpha[j],
                  c.floor[j], c.at ? c.at[2 * row] : c.pos + row, part);
    if (!c.cache[j]) return;   // each thread its own values, as clip_head() and rms_head() left them
    long long cell = (c.at ? c.at[0] : c.pos) + row;
    if (c.ring > 0) cell %= c.ring;
    if (KV != kKvF16) {
        kv_store<KV>(v, c.cache[j], cell, c.heads[j], c.dim[j], head, part);
        return;
    }
    __half* to = (__half*) c.cache[j] + (size_t) cell * c.heads[j] * c.dim[j] + (size_t) head * c.dim[j];
    for (int i = threadIdx.x; i < c.dim[j]; i += blockDim.x) to[i] = __float2half(v[i]);
}

__global__ void ink_head_rms_kernel(float* x, int dim, int heads, float eps) {
    __shared__ float part[128 / WARP];
    rms_head(x + size_t(blockIdx.x) * dim, dim, eps, part);
}

// ink_conv_add()'s channel c of one token
__device__ __forceinline__ void conv_add_at(const float* x, float* state, const float* __restrict__ w,
                                            float* __restrict__ out, float* acc, float* keep, float a, int mode,
                                            int channels, int taps, float norm, int c) {
    const float y = conv_value(x, state, w, nullptr, channels, 1, taps, 0, c, norm);
    out[c] = y;
    conv_state_at(x, state, channels, taps, 1, c);
    if (mode == 0) {
        acc[c] = acc[c] + y * a;
    } else {
        if (mode == 1) keep[c] = acc[c];
        acc[c] = y;
    }
}

__global__ void ink_conv_add_kernel(const float* x, float* state, const float* __restrict__ w,
                                    float* __restrict__ out, float* acc, float* keep, float a, int mode, int channels,
                                    int taps, float norm) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_add_at(x, state, w, out, acc, keep, a, mode, channels, taps, norm, c);
}

// ink_conv_add_rows(): token blockIdx.y's channels, a row of them on, with its own state
__global__ void ink_conv_add_rows_kernel(const float* x, InkStateRows state, const float* __restrict__ w,
                                         float* __restrict__ out, float* acc, float* keep, float a, int mode,
                                         int channels, int taps, float norm) {
    pdl_trigger();
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t t = size_t(blockIdx.y) * channels;
    conv_add_at(x + t, state.p[blockIdx.y], w, out + t, acc + t, keep ? keep + t : nullptr, a, mode, channels, taps,
                norm, c);
}

__global__ void ink_moe_conv_add_kernel(const float* x, const float* w, const float* __restrict__ scale,
                                        const int* ids, int n_used,
                                        float* fo, float* state, const float* __restrict__ cw, float* __restrict__ out,
                                        float* acc, float a, int channels, int taps, float norm) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels) return;
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const float wk = scale ? w[k] * scale[ids[k]] : w[k];   // expert_weights_kernel's product
        s += wk * x[size_t(k) * channels + i];
    }
    fo[i] = 0.0f + s;   // moe_sum() onto the zeros fo was
    const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, 0, i, norm);
    out[i] = y;
    conv_state_at(fo, state, channels, taps, 1, i);
    acc[i] = acc[i] + y * a;
}

__global__ void ink_moe_conv_add_rows_kernel(const float* x, const float* w, const float* __restrict__ scale,
                                             const int* ids, int n_used, float* fo, float* state,
                                             const float* __restrict__ cw, float* __restrict__ out, float* acc, float a,
                                             int channels, int taps, int rows, float norm, float* snap,
                                             size_t snap_stride, unsigned snap_bits) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels) return;
    for (int t = 0; t < rows; ++t) {
        float s = 0.0f;
        const int base = t * n_used;
        for (int k = 0; k < n_used; ++k) {
            const float wk = scale ? w[base + k] * scale[ids[base + k]] : w[base + k];
            s += wk * x[size_t(base + k) * channels + i];
        }
        const size_t idx = size_t(t) * channels + i;
        fo[idx] = 0.0f + s;
        const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, t, i, norm);
        out[idx] = y;
        acc[idx] = acc[idx] + y * a;
    }
    if (snap && snap_bits) {
        int k = 0;
        for (unsigned b = snap_bits; b; b &= b - 1, ++k)
            conv_state_into(fo, state, snap + size_t(k) * snap_stride, channels, taps, __ffs(b), i);
    }
    conv_state_at(fo, state, channels, taps, rows, i);
}

__global__ void ink_moe_sum_rows_kernel(const float* x, const float* w, const float* __restrict__ scale, const int* ids,
                                        int n_used, float* fo, int channels, int rows) {
    pdl_trigger();
    pdl_wait();
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * channels) return;
    const int t = int(idx / channels), i = int(idx % channels);
    float s = 0.0f;
    const int base = t * n_used;
    for (int k = 0; k < n_used; ++k) {
        const float wk = scale ? w[base + k] * scale[ids[base + k]] : w[base + k];
        s += wk * x[size_t(base + k) * channels + i];
    }
    fo[idx] = 0.0f + s;
}

__global__ void ink_conv_state_update_kernel(const float* __restrict__ x, float* state, float* snap, size_t stride,
                                             unsigned bits, int channels, int taps, int rows) {
    pdl_trigger();
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    if (snap && bits) {
        int k = 0;
        for (unsigned b = bits; b; b &= b - 1, ++k)
            conv_state_into(x, state, snap + size_t(k) * stride, channels, taps, __ffs(b), c);
    }
    conv_state_at(x, state, channels, taps, rows, c);
}

__global__ void ink_conv_state_update2_kernel(const float* __restrict__ x0, float* state0, float* snap0, int rows0,
                                              const float* __restrict__ x1, float* state1, float* snap1, int rows1,
                                              size_t stride, unsigned bits, int channels, int taps) {
    pdl_trigger();
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* x = blockIdx.y ? x1 : x0;
    float* state = blockIdx.y ? state1 : state0;
    float* snap = blockIdx.y ? snap1 : snap0;
    const int rows = blockIdx.y ? rows1 : rows0;
    if (snap && bits) {
        int k = 0;
        for (unsigned b = bits; b; b &= b - 1, ++k)
            conv_state_into(x, state, snap + size_t(k) * stride, channels, taps, __ffs(b), c);
    }
    conv_state_at(x, state, channels, taps, rows, c);
}

struct ConvMixArgs {
    MixArgs m;
    const float* cx;
    float* state;
    const float* cw;
    float* ao;
    float* acc;
    float* keep;
    float a_scale;
    float cnorm;
    int mode;
    int taps;
};

template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_conv_mix_kernel(ConvMixArgs c, int n_embd) {
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x;
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    const bool fast4 = (c.taps == 4);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            const float x0 = c.cx[i];
            float cacc = 0.0f;
            if (fast4) {
                const float4 cw4 = reinterpret_cast<const float4*>(c.cw)[i];
                const float s0 = c.state[i];
                const float s1 = c.state[size_t(n_embd) + i];
                const float s2 = c.state[size_t(2) * n_embd + i];
                cacc += s0 * cw4.x;
                cacc += s1 * cw4.y;
                cacc += s2 * cw4.z;
                cacc += x0 * cw4.w;
                c.state[i] = s1;
                c.state[size_t(n_embd) + i] = s2;
                c.state[size_t(2) * n_embd + i] = x0;
            } else {
                for (int j = 0; j < c.taps - 1; ++j)
                    cacc += c.state[size_t(j) * n_embd + i] * c.cw[size_t(i) * c.taps + j];
                cacc += x0 * c.cw[size_t(i) * c.taps + (c.taps - 1)];
                conv_state_at(c.cx, c.state, n_embd, c.taps, 1, i);
            }
            const float y = (x0 + cacc) * c.cnorm;
            c.ao[i] = y;
            const float old_r = c.acc[i];
            float new_r;
            if (c.mode == 0) {
                new_r = old_r + y * c.a_scale;
            } else {
                if (c.mode == 1) c.keep[i] = old_r;
                new_r = y;
            }
            c.acc[i] = new_r;
            float q[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) q[j] = c.m.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = (s == NS - 1) ? new_r : (c.mode == 1 && s == NS - 2) ? old_r : c.m.s[s][i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * q[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(c.m, x, sum, n_embd);
}

template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_conv_mix_rows_kernel(ConvMixArgs c, int n_embd) {
    pdl_trigger();
    pdl_wait();
    const int t = int(blockIdx.x), tid = threadIdx.x;
    const size_t row = size_t(t) * n_embd;
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    const bool fast4 = (c.taps == 4);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            const float xt = c.cx[row + i];
            float cacc = 0.0f;
            if (fast4) {
                const float4 cw4 = reinterpret_cast<const float4*>(c.cw)[i];
                const float p0 = t >= 3 ? c.cx[size_t(t - 3) * n_embd + i] : c.state[size_t(t) * n_embd + i];
                const float p1 = t >= 2 ? c.cx[size_t(t - 2) * n_embd + i] : c.state[size_t(t + 1) * n_embd + i];
                const float p2 = t >= 1 ? c.cx[size_t(t - 1) * n_embd + i] : c.state[size_t(t + 2) * n_embd + i];
                cacc += p0 * cw4.x;
                cacc += p1 * cw4.y;
                cacc += p2 * cw4.z;
                cacc += xt * cw4.w;
            } else {
                for (int j = 0; j < c.taps; ++j) {
                    const int u = t - (c.taps - 1 - j);
                    const float pv =
                        u >= 0 ? c.cx[size_t(u) * n_embd + i] : c.state[size_t(c.taps - 1 + u) * n_embd + i];
                    cacc += pv * c.cw[size_t(i) * c.taps + j];
                }
            }
            const float y = (xt + cacc) * c.cnorm;
            c.ao[row + i] = y;
            const float old_r = c.acc[row + i];
            float new_r;
            if (c.mode == 0) {
                new_r = old_r + y * c.a_scale;
            } else {
                if (c.mode == 1) c.keep[row + i] = old_r;
                new_r = y;
            }
            c.acc[row + i] = new_r;
            float q[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) q[j] = c.m.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = (s == NS - 1) ? new_r : (c.mode == 1 && s == NS - 2) ? old_r : c.m.s[s][row + i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * q[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(c.m, x, sum, n_embd);
}

struct MoeConvMixArgs {
    MixArgs m;
    const float* mx;
    const float* mw;
    const float* mscale;
    const int* mids;
    float* fo;
    float* state;
    const float* cw;
    float* fc;
    float* acc;
    float a_scale;
    float cnorm;
    int n_used;
    int taps;
};

template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_moe_conv_mix_kernel(MoeConvMixArgs c, int n_embd) {
    pdl_trigger();
    pdl_wait();
    __shared__ float swk[16];
    const int tid = threadIdx.x;
    if (tid < c.n_used && tid < 16) swk[tid] = c.mscale ? c.mw[tid] * c.mscale[c.mids[tid]] : c.mw[tid];
    __syncthreads();
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    const bool fast4 = (c.taps == 4);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            float ms = 0.0f;
            for (int k = 0; k < c.n_used; ++k) {
                const float wk = k < 16 ? swk[k] : (c.mscale ? c.mw[k] * c.mscale[c.mids[k]] : c.mw[k]);
                ms += wk * c.mx[size_t(k) * n_embd + i];
            }
            const float f0 = 0.0f + ms;
            c.fo[i] = f0;
            float cacc = 0.0f;
            if (fast4) {
                const float4 cw4 = reinterpret_cast<const float4*>(c.cw)[i];
                const float s0 = c.state[i];
                const float s1 = c.state[size_t(n_embd) + i];
                const float s2 = c.state[size_t(2) * n_embd + i];
                cacc += s0 * cw4.x;
                cacc += s1 * cw4.y;
                cacc += s2 * cw4.z;
                cacc += f0 * cw4.w;
                c.state[i] = s1;
                c.state[size_t(n_embd) + i] = s2;
                c.state[size_t(2) * n_embd + i] = f0;
            } else {
                for (int j = 0; j < c.taps - 1; ++j)
                    cacc += c.state[size_t(j) * n_embd + i] * c.cw[size_t(i) * c.taps + j];
                cacc += f0 * c.cw[size_t(i) * c.taps + (c.taps - 1)];
                conv_state_at(c.fo, c.state, n_embd, c.taps, 1, i);
            }
            const float y = (f0 + cacc) * c.cnorm;
            c.fc[i] = y;
            const float new_r = c.acc[i] + y * c.a_scale;
            c.acc[i] = new_r;
            float q[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) q[j] = c.m.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = (s == NS - 1) ? new_r : c.m.s[s][i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * q[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(c.m, x, sum, n_embd);
}

template <int NS, int NQ>
struct ConvMixOne {
    static void launch(dim3 grid, cudaStream_t s, const ConvMixArgs& c, int n_embd) {
        launch_pdl(ink_conv_mix_kernel<NS, NQ>, grid, dim3(kMixThreads), 0, s, c, n_embd);
    }
};

template <int NS, int NQ>
struct ConvMixRows {
    static void launch(dim3 grid, cudaStream_t s, const ConvMixArgs& c, int n_embd) {
        launch_pdl(ink_conv_mix_rows_kernel<NS, NQ>, grid, dim3(kMixThreads), 0, s, c, n_embd);
    }
};

template <int NS, int NQ>
struct MoeConvMixOne {
    static void launch(dim3 grid, cudaStream_t s, const MoeConvMixArgs& c, int n_embd) {
        launch_pdl(ink_moe_conv_mix_kernel<NS, NQ>, grid, dim3(kMixThreads), 0, s, c, n_embd);
    }
};

struct QkvArgs {
    InkQkv a;
    float k_norm, v_norm;
};

// ink_qkv(): blocks [0, n_head) Q's heads, then K's n_kv, V's n_kv, and the relative positions' n_head; 128 threads.
template <int KV>
__device__ __forceinline__ void qkv_block(const InkQkv& a, float k_norm, float v_norm, float* part) {
    const long long p = a.at ? a.at[0] : (long long) a.pos;
    int b = blockIdx.x;
    if (b < a.n_head) {
        clip_head(a.q + size_t(b) * a.dim, a.q_scale ? a.q_scale + size_t(b) * a.dim : nullptr, a.qk_thr, a.dim,
                  a.alpha, a.floor, p, part);
        return;
    }
    b -= a.n_head;
    if (b < 2 * a.n_kv) {
        const bool is_v = b >= a.n_kv;
        const int h = is_v ? b - a.n_kv : b, channels = a.n_kv * a.dim, i = threadIdx.x;
        const float* x = is_v ? a.vraw : a.kraw;
        float* state = is_v ? a.vstate : a.kstate;
        float* out = is_v ? a.v : a.k;
        if (i < a.dim) {
            const int c = h * a.dim + i;
            out[c] = conv_value(x, state, is_v ? a.vw : a.kw, is_v ? a.vdyn : a.kdyn, channels, a.n_kv, a.taps, 0, c,
                                is_v ? v_norm : k_norm);
            conv_state_at(x, state, channels, a.taps, 1, c);
        }
        float* head = out + size_t(h) * a.dim;
        if (is_v) rms_head(head, a.dim, a.eps, part);
        else clip_head(head, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, p, part);
        uint16_t* dst_cache = is_v ? a.vals : a.keys;
        if (dst_cache) {
            const long long row = a.ring > 0 ? p % a.ring : p;
            if (KV != kKvF16) kv_store<KV>(head, dst_cache, row, a.n_kv, a.dim, h, part);
            else if (i < a.dim)
                ((__half*) dst_cache)[size_t(row) * channels + size_t(h) * a.dim + i] = __float2half(head[i]);
        }
        return;
    }
    b -= 2 * a.n_kv;
    clip_head(a.r + size_t(b) * a.n_rel, a.r_scale ? a.r_scale + size_t(b) * a.n_rel : nullptr, a.rel_thr, a.n_rel,
              a.alpha, a.floor, p, part);
}

template <int KV>
__global__ void ink_qkv_kernel(QkvArgs g) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[128 / WARP];
    qkv_block<KV>(g.a, g.k_norm, g.v_norm, part);
}

// ink_qkv_rows(): token blockIdx.y's blocks, its rows of the products and outputs, its states, caches and position
template <int KV>
__global__ void ink_qkv_rows_kernel(QkvArgs g, InkQkvRows r) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[128 / WARP];
    const int t = blockIdx.y;
    InkQkv a = g.a;
    const size_t kv = size_t(a.n_kv) * a.dim, dyn = size_t(a.taps) * a.n_kv;
    a.q += size_t(t) * a.n_head * a.dim;
    a.r += size_t(t) * a.n_head * a.n_rel;
    a.kraw += t * kv;
    a.vraw += t * kv;
    if (a.kdyn) a.kdyn += t * dyn;
    if (a.vdyn) a.vdyn += t * dyn;
    a.k += t * kv;
    a.v += t * kv;
    a.kstate = r.kstate[t];
    a.vstate = r.vstate[t];
    a.keys = r.keys[t];
    a.vals = r.vals[t];
    a.at += 2 * t;
    qkv_block<KV>(a, g.k_norm, g.v_norm, part);
}

#if !defined(__HIPCC__)
// Window (2..8 contiguous rows of one sequence) fused K/V conv + snapshots + Q/K/V/R clips + KV store.
// Grid: 2 * rows * n_head + 2 * n_kv blocks, 128 threads.  Bit-identical to ink_conv_few + ink_clips.
template <int KV>
__global__ void ink_qkv_win_kernel(QkvArgs g, int rows, float* ksnap, float* vsnap, size_t snap_stride,
                                   unsigned snap_bits) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[128 / WARP];
    const InkQkv& a = g.a;
    int b = int(blockIdx.x);
    if (b < rows * a.n_head) {
        const int row = b / a.n_head, head = b % a.n_head;
        const long long p = a.at ? a.at[2 * row] : (long long) a.pos + row;
        clip_head(a.q + (size_t(row) * a.n_head + head) * a.dim,
                  a.q_scale ? a.q_scale + size_t(head) * a.dim : nullptr, a.qk_thr, a.dim, a.alpha, a.floor, p, part);
        return;
    }
    b -= rows * a.n_head;
    if (b < 2 * a.n_kv) {
        const bool is_v = b >= a.n_kv;
        const int h = is_v ? b - a.n_kv : b, channels = a.n_kv * a.dim, i = threadIdx.x;
        const float* x = is_v ? a.vraw : a.kraw;
        float* state = is_v ? a.vstate : a.kstate;
        const float* cw = is_v ? a.vw : a.kw;
        const float* dyn = is_v ? a.vdyn : a.kdyn;
        float* out = is_v ? a.v : a.k;
        const float cnorm = is_v ? g.v_norm : g.k_norm;
        void* cache = is_v ? (void*) a.vals : (void*) a.keys;
        for (int t = 0; t < rows; ++t) {
            if (i < a.dim) {
                const int c = h * a.dim + i;
                out[size_t(t) * channels + c] = conv_value(x, state, cw, dyn, channels, a.n_kv, a.taps, t, c, cnorm);
            }
            __syncthreads();
            float* head = out + (size_t(t) * a.n_kv + h) * a.dim;
            const long long pt = a.at ? a.at[2 * t] : (long long) a.pos + t;
            if (is_v) rms_head(head, a.dim, a.eps, part);
            else clip_head(head, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, pt, part);
            if (cache) {
                long long cell = (a.at ? a.at[0] : (long long) a.pos) + t;
                if (a.ring > 0) cell %= a.ring;
                if (KV != kKvF16) kv_store<KV>(head, cache, cell, a.n_kv, a.dim, h, part);
                else if (i < a.dim)
                    ((__half*) cache)[size_t(cell) * channels + size_t(h) * a.dim + i] = __float2half(head[i]);
            }
            __syncthreads();
        }
        if (i < a.dim) {
            const int c = h * a.dim + i;
            float* snap = is_v ? vsnap : ksnap;
            if (snap && snap_bits) {
                int k = 0;
                for (unsigned sb = snap_bits; sb; sb &= sb - 1, ++k)
                    conv_state_into(x, state, snap + size_t(k) * snap_stride, channels, a.taps, __ffs(sb), c);
            }
            conv_state_at(x, state, channels, a.taps, rows, c);
        }
        return;
    }
    b -= 2 * a.n_kv;
    const int row = b / a.n_head, head = b % a.n_head;
    const long long p = a.at ? a.at[2 * row] : (long long) a.pos + row;
    clip_head(a.r + (size_t(row) * a.n_head + head) * a.n_rel,
              a.r_scale ? a.r_scale + size_t(head) * a.n_rel : nullptr, a.rel_thr, a.n_rel, a.alpha, a.floor, p, part);
}
#endif

__global__ void ink_mul_sigmoid_kernel(float* x, const float* __restrict__ gate, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void ink_store_ring_kernel(const float* __restrict__ x, __half* __restrict__ cache, int n, long long pos,
                                      int rows, int ring) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * n) return;
    const long long t = (long long) (idx / n);
    cache[size_t((pos + t) % ring) * n + idx % n] = __float2half(x[idx]);
}

__global__ void ink_softcap_kernel(float* logits, int n_keep, int n_all, int rows, float cap) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * n_all) return;
    logits[idx] = (int) (idx % n_all) < n_keep ? cap * tanhf(logits[idx] / cap) : -INFINITY;
}

__global__ void ink_loopcd_extrap_kernel(float* dst, const float* __restrict__ ref, float omega, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = dst[i];
        dst[i] = v + omega * (v - ref[i]);
    }
}

__global__ void ink_defer_add_kernel(const float* __restrict__ def, float* __restrict__ dst,
                                     const float* __restrict__ prev_w, float* __restrict__ prev_state,
                                     float* __restrict__ prev_snap, size_t snap_stride, unsigned snap_bits,
                                     int channels, int taps, int rows, float norm) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    if (!prev_w) {
        for (int t = 0; t < rows; ++t) {
            const size_t idx = size_t(t) * channels + c;
            dst[idx] += def[idx];
        }
        return;
    }
    float w_c[8], d_t[8];
    for (int j = 0; j < taps; ++j) w_c[j] = prev_w[size_t(c) * taps + j];
    for (int t = 0; t < rows; ++t) d_t[t] = def[size_t(t) * channels + c];
    if (rows == 1) {
        // Match the solo bell and independent rows before updating the
        // previous pass's state and any snapshots below.
        dst[c] += d_t[0] * (1.0f + w_c[taps - 1]) * norm;
    } else {
        for (int t = 0; t < rows; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < taps && k <= t; ++k) acc += d_t[t - k] * w_c[taps - 1 - k];
            dst[size_t(t) * channels + c] += (d_t[t] + acc) * norm;
        }
    }
    const int keep = taps - 1;
    if (prev_state) {
        for (int k = 0; k < keep; ++k) {
            const int u = rows - keep + k;
            if (u >= 0) prev_state[size_t(k) * channels + c] += d_t[u];
        }
    }
    if (prev_snap && snap_bits) {
        int sidx = 0;
        for (unsigned b = snap_bits; b; b &= b - 1, ++sidx) {
            const int r_snap = __ffs(b);
            float* sp = prev_snap + size_t(sidx) * snap_stride;
            for (int k = 0; k < keep; ++k) {
                const int u = r_snap - keep + k;
                if (u >= 0) sp[size_t(k) * channels + c] += d_t[u];
            }
        }
    }
}

__global__ void ink_defer_add_rows_kernel(const float* __restrict__ def, float* __restrict__ dst,
                                          const float* __restrict__ prev_w, InkStateRows prev_state,
                                          int channels, int taps, float norm) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const size_t idx = size_t(t) * channels + c;
    const float d = def[idx];
    if (!prev_w) {
        dst[idx] += d;
        return;
    }
    const float y = d * (1.0f + prev_w[size_t(c) * taps + (taps - 1)]) * norm;
    dst[idx] += y;
    if (prev_state.p[t]) prev_state.p[t][size_t(taps - 2) * channels + c] += d;
}

__global__ void bell_add_ink_defer_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                          float* __restrict__ fo, const float* hy_def0, const float* hy_def1,
                                          float* __restrict__ def_dst, const float* __restrict__ prev_w,
                                          float* __restrict__ prev_state, int channels, int taps, int rows,
                                          float norm) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        const int total = rows * channels;
        if (s_imm != 0) {
            for (int i = threadIdx.x; i < total; i += blockDim.x) fo[i] += *(volatile const float*) (hy_imm + i);
        }
        if (s_def != 0 && def_dst != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            if (!prev_w) {
                for (int i = threadIdx.x; i < total; i += blockDim.x)
                    def_dst[i] += *(volatile const float*) (hd + i);
            } else if (rows == 1) {
                for (int c = threadIdx.x; c < channels; c += blockDim.x) {
                    const float d = *(volatile const float*) (hd + c);
                    const float y = d * (1.0f + prev_w[size_t(c) * taps + (taps - 1)]) * norm;
                    def_dst[c] += y;
                    if (prev_state) prev_state[size_t(taps - 2) * channels + c] += d;
                }
            } else {
                const int keep = taps - 1;
                for (int c = threadIdx.x; c < channels; c += blockDim.x) {
                    float w_c[8], d_t[8];
                    for (int j = 0; j < taps; ++j) w_c[j] = prev_w[size_t(c) * taps + j];
                    for (int t = 0; t < rows; ++t) d_t[t] = *(volatile const float*) (hd + size_t(t) * channels + c);
                    for (int t = 0; t < rows; ++t) {
                        float acc = 0.0f;
                        for (int k = 0; k < taps && k <= t; ++k) acc += d_t[t - k] * w_c[taps - 1 - k];
                        def_dst[size_t(t) * channels + c] += (d_t[t] + acc) * norm;
                    }
                    if (prev_state) {
                        for (int k = 0; k < keep; ++k) {
                            const int u = rows - keep + k;
                            if (u >= 0) prev_state[size_t(k) * channels + c] += d_t[u];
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

__global__ void bell_add_ink_defer_rows_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                               float* __restrict__ fo, const float* hy_def0, const float* hy_def1,
                                               float* __restrict__ def_dst, const float* __restrict__ prev_w,
                                               InkStateRows prev_states, int channels, int taps, int rows, float norm) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        const int total = rows * channels;
        if (s_imm != 0) {
            for (int i = threadIdx.x; i < total; i += blockDim.x) fo[i] += *(volatile const float*) (hy_imm + i);
        }
        if (s_def != 0 && def_dst != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            if (!prev_w) {
                for (int i = threadIdx.x; i < total; i += blockDim.x)
                    def_dst[i] += *(volatile const float*) (hd + i);
            } else {
                for (int c = threadIdx.x; c < channels; c += blockDim.x) {
                    // Match ink_defer_add_rows_kernel and the single-row bell.
                    const float wc = 1.0f + prev_w[size_t(c) * taps + (taps - 1)];
                    for (int t = 0; t < rows; ++t) {
                        const size_t idx = size_t(t) * channels + c;
                        const float d = *(volatile const float*) (hd + idx);
                        def_dst[idx] += d * wc * norm;
                        if (prev_states.p[t]) prev_states.p[t][size_t(taps - 2) * channels + c] += d;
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


__device__ __forceinline__ float2 situ_scales(const ExpertScales& s, int row) {
    if (!s.gate && !s.up) return make_float2(1.0f, 1.0f);
    const int e = s.ids ? s.ids[row] : s.e[row];
    return make_float2(s.gate ? s.gate[e] : 1.0f, s.up ? s.up[e] : 1.0f);
}

// with q8: the rows also quantized, back to back as one vector (n a multiple of 32: a warp's values are a block)
__global__ void situ_rows_kernel(const float* gate_up, float* __restrict__ out, int n, float beta,
                                 float lb, ExpertScales s, QB* q8) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = situ_scales(s, blockIdx.y);
    const float g = row[i] * sc.x;
    float u = row[n + i] * sc.y;
    if (lb > 0.0f) u = lb * tanhf(u / lb);
    const float h = beta * tanhf(g / beta) / (1.0f + expf(-g)) * u;
    out[size_t(blockIdx.y) * n + i] = h;
    if (q8) q8_put(q8, (int) (size_t(blockIdx.y) * n + i), h);
}

struct Control3 {
    const float* cur[3];
    const float* msg[3];
    const float* ch[3];
    const void* gw[3];   // F32 or BF16
    const void* fw[3];
    float* out[3];
    int count;
};

// a warp value i of the three controllers: 6 products of rank values (gemv_set_warp_kernel's), then the gates
template <typename W>
__global__ void ink_control3_gate_kernel(Control3 c, int n, int rank) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    const int i = int(blockIdx.x) * 8 + int(threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;
    const size_t roff = size_t(blockIdx.y) * n, rch = size_t(blockIdx.y) * rank;
    float g[3], f[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (j >= c.count) break;
        const W* gr = static_cast<const W*>(c.gw[j]) + size_t(i) * rank;
        const W* fr = static_cast<const W*>(c.fw[j]) + size_t(i) * rank;
        const float* ch = c.ch[j] + rch;
        float ga = 0.0f, fa = 0.0f;
        for (int k = lane; k < rank; k += 32) {
            ga += wval(gr, k) * ch[k];
            fa += wval(fr, k) * ch[k];
        }
        g[j] = 0.0f + warp_sum(ga);
        f[j] = 0.0f + warp_sum(fa);
    }
    if (lane != 0) return;
    float cv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (j < c.count) cv[j] = c.cur[j][roff + i];
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (j < c.count) c.out[j][roff + i] = cv[j] - tanhf(f[j]) * cv[j] + tanhf(g[j]) * c.msg[j][roff + i];
}

}  // namespace

struct NormMany {
    const float* x[3];
    const float* w[3];
    float* y[3];
    QB* q[3];
};

// rms_norm_many_kernel's row (blockIdx.x the row, blockIdx.y the input), each value also quantized
__global__ void ink_norm_many_q8_kernel(NormMany m, int n, float eps) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[32];
    const size_t roff = size_t(blockIdx.x) * n;
    const float* xr = m.x[blockIdx.y] + roff;
    const float* __restrict__ w = m.w[blockIdx.y];
    float* yr = m.y[blockIdx.y] + roff;
    QB* qr = m.q[blockIdx.y] + size_t(blockIdx.x) * (n / 32);
    if (n <= kNormHeld * int(blockDim.x)) {   // the values read once and kept for the norm
        float v[kNormHeld];
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < kNormHeld; ++h) {
            const int i = threadIdx.x + h * blockDim.x;
            if (i < n) {
                v[h] = xr[i];
                ss += v[h] * v[h];
            }
        }
        ss = block_sum(ss, part);
        const float scale = 1.0f / sqrtf(ss / float(n) + eps);
#pragma unroll
        for (int h = 0; h < kNormHeld; ++h) {
            const int i = threadIdx.x + h * blockDim.x;
            if (i < n) {
                const float y = w ? v[h] * scale * w[i] : v[h] * scale;
                yr[i] = y;
                q8_put(qr, i, y);
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float y = w ? xr[i] * scale * w[i] : xr[i] * scale;
        yr[i] = y;
        q8_put(qr, i, y);
    }
}

// ink_gate_kernel's values of row blockIdx.x, then add_rms_q8() of them
__global__ void ink_gate_norm_q8_kernel(const float* cur, const float* msg, const float* gain, const float* forget,
                                        float* out, const float* __restrict__ w,
                                        float* y, QB* q, int n, float eps) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[32];
    const size_t roff = size_t(blockIdx.x) * n;
    cur += roff;
    msg += roff;
    gain += roff;
    forget += roff;
    out += roff;
    y += roff;
    q += size_t(blockIdx.x) * (n / 32);
    if (n <= kNormHeld * int(blockDim.x)) {   // the gated values kept for the norm
        float o[kNormHeld];
#pragma unroll
        for (int h = 0; h < kNormHeld; ++h) {
            const int i = threadIdx.x + h * blockDim.x;
            if (i < n) {
                const float c = cur[i];
                o[h] = c - tanhf(forget[i]) * c + tanhf(gain[i]) * msg[i];
                out[i] = o[h];
            }
        }
        add_rms_q8_held(o, w, y, q, n, eps, part);
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float c = cur[i];
        out[i] = c - tanhf(forget[i]) * c + tanhf(gain[i]) * msg[i];
    }
    add_rms_q8(out, w, y, q, n, eps, part);
}

void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void* stream) {
    if (count < 1 || count > 3 || n % 32 != 0) throw std::invalid_argument("ink_norm_many_q8: 1 to 3 rows of 32k");
    if (rows <= 0) return;
    NormMany m{};
    for (int j = 0; j < count; ++j) {
        m.x[j] = x[j];
        m.w[j] = w[j];
        m.y[j] = y[j];
        m.q[j] = (QB*) q8[j];
    }
    launch_pdl(ink_norm_many_q8_kernel, dim3(rows, count), dim3(sum_threads(n)), 0, cs(stream), m, n, eps);
    launched("ink_norm_many_q8");
}

void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream) {
    ink_norm_many_q8_rows(x, w, y, q8, count, n, 1, eps, stream);
}

void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) {
    const int threads = sum_threads(n);
    if (n % 32 != 0 || threads != std::min(1024, std::max(threads, n)))   // add_rms_norm_q8_1's block is this one
        throw std::invalid_argument("ink_gate_norm_q8: not add_rms_norm_q8_1's block");
    if (rows <= 0) return;
    launch_pdl(ink_gate_norm_q8_kernel, dim3(rows), dim3(threads), 0, cs(stream), cur, msg, gain, forget, out, w, y,
               (QB*) q8, n, eps);
    launched("ink_gate_norm_q8");
}

void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream) {
    ink_gate_norm_q8_rows(cur, msg, gain, forget, out, w, y, q8, n, 1, eps, stream);
}

void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries)
        throw std::invalid_argument("ink_mix: 1 to 6 states and 1 to 4 queries");
    if (rows <= 0) return;
    if (norm_out && sum_threads(n_embd) != kMixThreads)   // rms_norm()'s block must be this one
        throw std::invalid_argument("ink_mix_norm: a row of this width is normed by another block");
    MixArgs a{};
    for (int s = 0; s < states.n; ++s) a.s[s] = states.p[s];
    a.n = states.n;
    a.query = query;
    a.nq = n_query;
    for (int j = 0; j < n_query; ++j) a.out[j] = out[j];
    a.norm_w = norm_w;
    a.norm_out = norm_out;
    a.eps = eps;
    a.q8 = (QB*) q8;
    a.ffn = ffn;
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_mix_norm: quantized norm needs norm_out and multiple-of-32 width");
    launch_mix<MixOne>(a.n, a.nq, dim3(rows), cs(stream), a, n_embd);
    launched("ink_mix");
}

void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || jobs < 1 || jobs > kMixJobs)
        throw std::invalid_argument("ink_mix_many: 1 to 6 states, 1 to 4 queries, 1 to 12 jobs");
    if (rows <= 0) return;
    MixMany m{};
    for (int k = 0; k < jobs; ++k) {
        MixArgs& a = m.j[k];
        for (int s = 0; s < states.n; ++s) a.s[s] = states.p[s];
        a.n = states.n;
        a.query = query[k];
        a.nq = n_query;
        for (int j = 0; j < n_query; ++j) a.out[j] = out[k * n_query + j];
    }
    launch_mix<MixJobs>(states.n, n_query, dim3((unsigned) rows, (unsigned) jobs), cs(stream), m, n_embd);
    launched("ink_mix_many");
}

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    ink_mix_norm(states, query, n_query, out, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void* stream) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_cat_norm_set: 1 to 3 pairs");
    if (rows <= 0) return;
    CatNormSet s{};
    for (int j = 0; j < count; ++j) {
        s.cur[j] = cur[j];
        s.msg[j] = msg[j];
        s.out[j] = out[j];
    }
    ink_cat_norm_kernel<<<dim3(rows, count), 256, 0, cs(stream)>>>(s, n_embd);
    launched("ink_cat_norm");
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    ink_cat_norm_set(&cur, &msg, &out, 1, n_embd, rows, stream);
}

void ink_set_fast_ctrl(bool on) { g_fast_ctrl = on ? 1 : 0; }

bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch,
                   int count, int n_embd, int rank, int rows, void* stream, bool bf16) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_ctrl_down: 1 to 3 controllers");
    if (sum_threads(2 * n_embd) != 1024) return false;   // gemv_set_kernel's block is another
    if (rows <= 0) return true;
    CtrlDown d{};
    for (int j = 0; j < count; ++j) {
        d.cur[j] = cur[j];
        d.msg[j] = msg[j];
        d.w[j] = down[j];
        d.y[j] = ch[j];
    }
    if (fast_ctrl_on()) {
        if (bf16)
            launch_pdl(ink_ctrl_down_fast_kernel<uint16_t>, dim3(count * rank, rows), dim3(kFastDownThreads), 0,
                       cs(stream), d, n_embd, rank);
        else
            launch_pdl(ink_ctrl_down_fast_kernel<float>, dim3(count * rank, rows), dim3(kFastDownThreads), 0,
                       cs(stream), d, n_embd, rank);
        launched("ink_ctrl_down_fast");
        return true;
    }
#if !defined(__HIPCC__)
    const auto launch_down_rows = [&](auto dummy_w) {
        using W = decltype(dummy_w);
        const dim3 g(count * rank), b(kDownThreads);
        switch (rows) {
        case 2: launch_pdl(ink_ctrl_down_rows_kernel<W, 2>, g, b, 0, cs(stream), d, n_embd, rank); return;
        case 3: launch_pdl(ink_ctrl_down_rows_kernel<W, 3>, g, b, 0, cs(stream), d, n_embd, rank); return;
        case 4: launch_pdl(ink_ctrl_down_rows_kernel<W, 4>, g, b, 0, cs(stream), d, n_embd, rank); return;
        case 5: launch_pdl(ink_ctrl_down_rows_kernel<W, 5>, g, b, 0, cs(stream), d, n_embd, rank); return;
        case 6: launch_pdl(ink_ctrl_down_rows_kernel<W, 6>, g, b, 0, cs(stream), d, n_embd, rank); return;
        case 7: launch_pdl(ink_ctrl_down_rows_kernel<W, 7>, g, b, 0, cs(stream), d, n_embd, rank); return;
        default: launch_pdl(ink_ctrl_down_rows_kernel<W, 8>, g, b, 0, cs(stream), d, n_embd, rank); return;
        }
    };
    static const bool down_rows_on = env::env_flag_default("STRATA_INK_DOWN_ROWS", true);
    if (rows >= 2 && rows <= 8 && down_rows_on) {
        if (bf16) launch_down_rows(uint16_t{});
        else launch_down_rows(float{});
        launched("ink_ctrl_down");
        return true;
    }
#endif
    if (bf16)
        launch_pdl(ink_ctrl_down_kernel<uint16_t>, dim3(count * rank, rows), dim3(kDownThreads), 0, cs(stream), d,
                   n_embd, rank);
    else
        launch_pdl(ink_ctrl_down_kernel<float>, dim3(count * rank, rows), dim3(kDownThreads), 0, cs(stream), d, n_embd,
                   rank);
    launched("ink_ctrl_down");
    return true;
}

void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void* stream) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_gate_set: 1 to 3 controllers");
    if (n == 0) return;
    GateSet s{};
    for (int j = 0; j < count; ++j) {
        s.cur[j] = cur[j];
        s.msg[j] = msg[j];
        s.gain[j] = gain[j];
        s.forget[j] = forget[j];
        s.out[j] = out[j];
    }
    s.count = count;
    ink_gate_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(s, n);
    launched("ink_gate");
}

// ink_ctrl_up_gate(): a prompt's gain and forget products of a controller and its gate in one launch.  A thread has
// one output (value o of a row) and its two weight rows in registers, and goes through kUpTokens tokens whose ch rows
// the block holds.  Each product is one fmaf after the other over the rank in its order from 0, as hipblasSgemm's
// kernel for these shapes does it (the same bits on gfx1201 under ROCm 7.2 and 10.2; inkling2_test's ctrl_up_gate
// checks it against lin()'s launches), then ink_gate_kernel's arithmetic on them.
constexpr int kUpThreads = 256, kUpTokens = 32, kUpRank = 64;

template <typename W>
__global__ void __launch_bounds__(kUpThreads) ink_ctrl_up_gate_kernel(const float* cur, const float* msg,
                                                                      const float* __restrict__ ch,
                                                                      const W* __restrict__ gw,
                                                                      const W* __restrict__ fw, float* out,
                                                                      int n_embd, int rows) {
    __shared__ __align__(16) float sc[kUpTokens][kUpRank];
    const int o = blockIdx.x * kUpThreads + threadIdx.x, t0 = blockIdx.y * kUpTokens;
    const int nt = min(kUpTokens, rows - t0);
    for (int i = threadIdx.x; i < kUpTokens * kUpRank; i += kUpThreads) {
        const int t = i / kUpRank;
        sc[t][i % kUpRank] = t < nt ? ch[size_t(t0 + t) * kUpRank + i % kUpRank] : 0.0f;
    }
    __syncthreads();
    if (o >= n_embd) return;
    float g[kUpRank], f[kUpRank];
#pragma unroll
    for (int k = 0; k < kUpRank; ++k) {
        g[k] = wval(gw, size_t(o) * kUpRank + k);
        f[k] = wval(fw, size_t(o) * kUpRank + k);
    }
    for (int t = 0; t < nt; ++t) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int k = 0; k < kUpRank; k += 4) {
            const float4 x = *reinterpret_cast<const float4*>(&sc[t][k]);
            a = fmaf(x.x, g[k], a), b = fmaf(x.x, f[k], b);
            a = fmaf(x.y, g[k + 1], a), b = fmaf(x.y, f[k + 1], b);
            a = fmaf(x.z, g[k + 2], a), b = fmaf(x.z, f[k + 2], b);
            a = fmaf(x.w, g[k + 3], a), b = fmaf(x.w, f[k + 3], b);
        }
        const size_t i = size_t(t0 + t) * n_embd + o;
        const float c = cur[i];
        out[i] = c - tanhf(b) * c + tanhf(a) * msg[i];
    }
}

bool ink_ctrl_up_gate(const float* cur, const float* msg, const float* ch, const void* gain, const void* forget,
                      float* out, int n_embd, int rank, int rows, void* stream, bool bf16) {
    if (rank != kUpRank || rows <= 0) return false;
    const dim3 g(grid((size_t) n_embd, kUpThreads), grid((size_t) rows, kUpTokens));
    if (bf16)
        ink_ctrl_up_gate_kernel<uint16_t><<<g, kUpThreads, 0, cs(stream)>>>(
            cur, msg, ch, (const uint16_t*) gain, (const uint16_t*) forget, out, n_embd, rows);
    else
        ink_ctrl_up_gate_kernel<float><<<g, kUpThreads, 0, cs(stream)>>>(cur, msg, ch, (const float*) gain,
                                                                          (const float*) forget, out, n_embd, rows);
    launched("ink_ctrl_up_gate");
    return true;
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    ink_gate_set(&cur, &msg, &gain, &forget, &out, 1, n, stream);
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv: 2 to 8 taps");
    if (rows <= 0) return;
    const float norm = 1.0f / std::sqrt((float) ((dyn ? 2 : 1) * taps + 1));
    if (rows <= kConvFew) {   // a window's: 384 launches fewer in Inkling 2 Mini's pass
        InkConv j;
        j.x = x, j.state = state, j.w = w, j.dyn = dyn, j.out = out, j.snap = snap_bits ? snap : nullptr;
        ink_conv_few(j, InkConv{}, channels, heads, taps, rows, stream, snap_stride, snap_bits);
        return;
    }
    ink_conv_kernel<<<grid((size_t) rows * channels, 256), 256, 0, cs(stream)>>>(x, state, w, dyn, out, channels,
                                                                                  heads, taps, rows, norm);
    launched("ink_conv");
    if (snap && snap_bits) {
        ink_conv_snaps_kernel<<<grid((size_t) channels, 256), 256, 0, cs(stream)>>>(x, state, snap, snap_stride,
                                                                                    snap_bits, channels, taps);
        launched("ink_conv_snaps");
    }
    ink_conv_state_kernel<<<grid((size_t) channels, 256), 256, 0, cs(stream)>>>(x, state, channels, taps, rows);
    launched("ink_conv_state");
}

void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream,
                  size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_few: 2 to 8 taps, 1 to 8 rows");
    InkConv ja = a, jb = b;   // ink_conv()'s norm, made on the host as it makes it
    ja.norm = 1.0f / std::sqrt((float) ((a.dyn ? 2 : 1) * taps + 1));
    jb.norm = 1.0f / std::sqrt((float) ((b.dyn ? 2 : 1) * taps + 1));
    ink_conv_few_kernel<<<dim3(grid((size_t) channels, 256), b.x ? 2 : 1), 256, 0, cs(stream)>>>(
        ja, jb, snap_stride, snap_bits, channels, heads, taps, rows);
    launched("ink_conv_few");
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add: 2 to 8 taps");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    launch_pdl(ink_conv_add_kernel, dim3(grid((size_t) channels, 256)), dim3(256), 0, cs(stream), x, state, w, out,
               acc, keep, a, mode, channels, taps, norm);
    launched("ink_conv_add");
}

void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep,
                       float a, int mode, int channels, int taps, int rows, void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add_rows: 2 to 8 taps");
    if (rows < 1 || rows > kInkRows) throw std::invalid_argument("ink_conv_add_rows: 1 to kInkRows tokens");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));   // ink_conv_add()'s
    launch_pdl(ink_conv_add_rows_kernel, dim3(grid((size_t) channels, 256), rows), dim3(256), 0, cs(stream), x, state,
               w, out, acc, keep, a, mode, channels, taps, norm);
    launched("ink_conv_add_rows");
}

void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                      void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_moe_conv_add: 2 to 8 taps");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    launch_pdl(ink_moe_conv_add_kernel, dim3(grid((size_t) channels, 256)), dim3(256), 0, cs(stream), x, w, scale, ids,
               n_used, fo, state, cw, out, acc, a, channels, taps, norm);
    launched("ink_moe_conv_add");
}

void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                           float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                           int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_moe_conv_add_rows: 2 to 8 taps, 1 to 8 rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    launch_pdl(ink_moe_conv_add_rows_kernel, dim3(grid((size_t) channels, 256)), dim3(256), 0, cs(stream), x, w, scale,
               ids, n_used, fo, state, cw, out, acc, a, channels, taps, rows, norm, snap, snap_stride, snap_bits);
    launched("ink_moe_conv_add_rows");
}

void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      int channels, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(ink_moe_sum_rows_kernel, dim3(grid((size_t) rows * channels, 256)), dim3(256), 0, cs(stream), x, w,
               scale, ids, n_used, fo, channels, rows);
    launched("ink_moe_sum_rows");
}

void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void* stream) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_state_update: 2 to 8 taps, 1 to 8 rows");
    launch_pdl(ink_conv_state_update_kernel, dim3(grid((size_t) channels, 256)), dim3(256), 0, cs(stream), x, state,
               snap, snap_stride, snap_bits, channels, taps, rows);
    launched("ink_conv_state_update");
}

void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1,
                            float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits,
                            void* stream) {
    if (taps < 2 || taps > 8 || rows0 < 1 || rows0 > kConvFew || rows1 < 1 || rows1 > kConvFew)
        throw std::invalid_argument("ink_conv_state_update2: 2 to 8 taps, 1 to 8 rows");
    launch_pdl(ink_conv_state_update2_kernel, dim3(grid((size_t) channels, 256), 2), dim3(256), 0, cs(stream), x0,
               state0, snap0, rows0, x1, state1, snap1, rows1, snap_stride, snap_bits, channels, taps);
    launched("ink_conv_state_update2");
}

void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_conv_mix: unsupported shape");
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_conv_mix: quantized norm requires norm_out and 32k width");
    ConvMixArgs c{};
    for (int s = 0; s < states.n; ++s) c.m.s[s] = states.p[s];
    c.m.n = states.n;
    c.m.query = query;
    c.m.nq = n_query;
    for (int j = 0; j < n_query; ++j) c.m.out[j] = out[j];
    c.m.norm_w = norm_w;
    c.m.norm_out = norm_out;
    c.m.eps = eps;
    c.m.q8 = (QB*) q8;
    c.m.ffn = ffn;
    c.cx = x;
    c.state = state;
    c.cw = w;
    c.ao = ao;
    c.acc = acc;
    c.keep = keep;
    c.a_scale = a;
    c.cnorm = 1.0f / std::sqrt((float) (taps + 1));
    c.mode = mode;
    c.taps = taps;
    launch_mix<ConvMixOne>(states.n, n_query, dim3(1), cs(stream), c, n_embd);
    launched("ink_conv_mix");
}

void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8,
                       bool ffn) {
    if (rows <= 0) return;
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        rows > kConvFew || n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_conv_mix_rows: unsupported shape");
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_conv_mix_rows: quantized norm requires norm_out and 32k width");
    ConvMixArgs c{};
    for (int s = 0; s < states.n; ++s) c.m.s[s] = states.p[s];
    c.m.n = states.n;
    c.m.query = query;
    c.m.nq = n_query;
    for (int j = 0; j < n_query; ++j) c.m.out[j] = out[j];
    c.m.norm_w = norm_w;
    c.m.norm_out = norm_out;
    c.m.eps = eps;
    c.m.q8 = (QB*) q8;
    c.m.ffn = ffn;
    c.cx = x;
    c.state = const_cast<float*>(state);
    c.cw = w;
    c.ao = ao;
    c.acc = acc;
    c.keep = keep;
    c.a_scale = a;
    c.cnorm = 1.0f / std::sqrt((float) (taps + 1));
    c.mode = mode;
    c.taps = taps;
    launch_mix<ConvMixRows>(states.n, n_query, dim3(rows), cs(stream), c, n_embd);
    launched("ink_conv_mix_rows");
}

void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states,
                      const float* query, int n_query, float* const* out, int n_embd, const float* norm_w,
                      float* norm_out, float eps, void* stream, void* q8) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_moe_conv_mix: unsupported shape");
    if (q8 && (!norm_out || n_embd % 32 != 0))
        throw std::invalid_argument("ink_moe_conv_mix: quantized norm requires norm_out and 32k width");
    MoeConvMixArgs c{};
    for (int s = 0; s < states.n; ++s) c.m.s[s] = states.p[s];
    c.m.n = states.n;
    c.m.query = query;
    c.m.nq = n_query;
    for (int j = 0; j < n_query; ++j) c.m.out[j] = out[j];
    c.m.norm_w = norm_w;
    c.m.norm_out = norm_out;
    c.m.eps = eps;
    c.m.q8 = (QB*) q8;
    c.m.ffn = 0;
    c.mx = x;
    c.mw = w;
    c.mscale = scale;
    c.mids = ids;
    c.fo = fo;
    c.state = state;
    c.cw = cw;
    c.fc = fc;
    c.acc = acc;
    c.a_scale = a;
    c.cnorm = 1.0f / std::sqrt((float) (taps + 1));
    c.n_used = n_used;
    c.taps = taps;
    launch_mix<MoeConvMixOne>(states.n, n_query, dim3(1), cs(stream), c, n_embd);
    launched("ink_moe_conv_mix");
}

#if defined(__HIPCC__)
// HIP: ink_clips() in one launch of a kernel of its own, and ink_qkv() as ink_conv_few() of K and V and then that.
// ink_clips_kernel and ink_qkv_kernel never finished on an RX 7900 XT (gfx1100) or an RX 9070 XT (gfx1201) under
// ROCm 7.2.4 (the first prompt or token of Inkling 2 Mini with them), and the same code built with any change to
// ink_clips_kernel finished: the compiler's code for those two, not their arithmetic.  This one picks its job by
// comparisons and copies the job's fields out, where ink_clips_kernel indexes the arrays by a counted loop; each block
// is a token's head through the same clip_head() / rms_head() and the same stores, so the bits are those of
// ink_clip(), ink_head_rms() and store_f16() / store_f16_at() / ink_store_ring() / kvq8_store() one at a time
// (poly_inkling2_test's clips and qkv cases compare them).
struct ClipJob {
    float* x;
    const float* scale;
    float thr, alpha, floor_;
    int dim, heads;
    bool rms;
    void* cache;
};

__device__ __forceinline__ ClipJob clip_job(const InkClips& c, int j) {
    switch (j) {
    case 0: return {c.x[0], c.scale[0], c.thr[0], c.alpha[0], c.floor[0], c.dim[0], c.heads[0], c.rms[0], c.cache[0]};
    case 1: return {c.x[1], c.scale[1], c.thr[1], c.alpha[1], c.floor[1], c.dim[1], c.heads[1], c.rms[1], c.cache[1]};
    case 2: return {c.x[2], c.scale[2], c.thr[2], c.alpha[2], c.floor[2], c.dim[2], c.heads[2], c.rms[2], c.cache[2]};
    default: return {c.x[3], c.scale[3], c.thr[3], c.alpha[3], c.floor[3], c.dim[3], c.heads[3], c.rms[3], c.cache[3]};
    }
}

template <int KV>
__launch_bounds__(128) __global__ void ink_clips_hip_kernel(InkClips c) {
    __shared__ float part[128 / WARP];
    const int e0 = c.rows * c.heads[0], e1 = e0 + c.rows * c.heads[1], e2 = e1 + c.rows * c.heads[2];
    const int bx = (int) blockIdx.x;
    const int j = bx < e0 ? 0 : bx < e1 ? 1 : bx < e2 ? 2 : 3;
    const int b = bx - (j == 0 ? 0 : j == 1 ? e0 : j == 2 ? e1 : e2);
    const ClipJob J = clip_job(c, j);
    const int row = b / J.heads, head = b % J.heads;
    float* v = J.x + (size_t(row) * J.heads + head) * J.dim;
    if (J.rms) rms_head(v, J.dim, c.eps, part);
    else
        clip_head(v, J.scale ? J.scale + size_t(head) * J.dim : nullptr, J.thr, J.dim, J.alpha, J.floor_,
                  c.at ? c.at[2 * row] : c.pos + row, part);
    if (!J.cache) return;   // each thread its own values, as clip_head() and rms_head() left them
    long long cell = (c.at ? c.at[0] : c.pos) + row;
    if (c.ring > 0) cell %= c.ring;
    if (KV == kKvQ8) {
        kvq8_store(v, (uint8_t*) J.cache, cell, J.heads, J.dim, head);
        return;
    }
    if (KV == kKvQ4) {
        kvq4_store(v, (uint8_t*) J.cache, cell, J.heads, J.dim, head);
        return;
    }
    __half* to = (__half*) J.cache + (size_t) cell * J.heads * J.dim + (size_t) head * J.dim;
    for (int i = threadIdx.x; i < J.dim; i += blockDim.x) to[i] = __float2half(v[i]);
}

static void clips_hip(const InkClips& c, void* stream) {
    if (c.kv8) throw std::logic_error("ink_clips: no FP8 caches under HIP");
    if (c.kvq8)
        for (int j = 0; j < 4; ++j)
            if (c.cache[j] && c.dim[j] % 32)
                throw std::invalid_argument("ink_clips: Q8_0 caches need heads of whole 32-value blocks");
    const int blocks = c.rows * (c.heads[0] + c.heads[1] + c.heads[2] + c.heads[3]);
    if (blocks <= 0) return;   // no heads: nothing to launch (a grid of 0 blocks is an error)
    auto* k = c.kvq8 ? ink_clips_hip_kernel<kKvQ8> : c.kvq4 ? ink_clips_hip_kernel<kKvQ4> : ink_clips_hip_kernel<kKvF16>;
    k<<<blocks, 128, 0, cs(stream)>>>(c);
    launched("ink_clips");
}
#endif

void ink_qkv(const InkQkv& a, void* stream) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1)
        throw std::invalid_argument("ink_qkv: heads of up to 128 values, 2 to 8 taps");
#if defined(__HIPCC__)
    if (a.kv8) throw std::logic_error("ink_qkv: no FP8 caches under HIP");
    InkConv ck, cv;   // ink_conv()'s of each, in one launch
    ck.x = a.kraw, ck.state = a.kstate, ck.w = a.kw, ck.dyn = a.kdyn, ck.out = a.k;
    cv.x = a.vraw, cv.state = a.vstate, cv.w = a.vw, cv.dyn = a.vdyn, cv.out = a.v;
    ink_conv_few(ck, cv, a.n_kv * a.dim, a.n_kv, a.taps, 1, stream, 0, 0);
    InkClips c;
    float* xs[4] = {a.q, a.k, a.v, a.r};
    const float* sc[4] = {a.q_scale, nullptr, nullptr, a.r_scale};
    const float thr[4] = {a.qk_thr, a.qk_thr, 0.f, a.rel_thr}, al[4] = {a.alpha, 0.f, 0.f, a.alpha};
    const float fl[4] = {a.floor, 1.f, 1.f, a.floor};
    const int dims[4] = {a.dim, a.dim, a.dim, a.n_rel}, hs[4] = {a.n_head, a.n_kv, a.n_kv, a.n_head};
    for (int j = 0; j < 4; ++j) {
        c.x[j] = xs[j], c.scale[j] = sc[j], c.thr[j] = thr[j], c.alpha[j] = al[j], c.floor[j] = fl[j];
        c.dim[j] = dims[j], c.heads[j] = hs[j];
    }
    c.rms[2] = true;
    c.eps = a.eps;
    c.pos = a.pos;
    c.at = a.at;
    c.rows = 1;
    c.cache[1] = a.keys;
    c.cache[2] = a.vals;
    c.ring = a.ring;
    c.kv8 = a.kv8;
    c.kvq8 = a.kvq8;
    c.kvq4 = a.kvq4;
    clips_hip(c, stream);
#else
    QkvArgs g{a, 1.0f / std::sqrt((float) ((a.kdyn ? 2 : 1) * a.taps + 1)),
              1.0f / std::sqrt((float) ((a.vdyn ? 2 : 1) * a.taps + 1))};
    launch_pdl(a.kvq8  ? ink_qkv_kernel<kKvQ8>
               : a.kvq4 ? ink_qkv_kernel<kKvQ4>
               : a.kv8 ? ink_qkv_kernel<kKvFp8>
                       : ink_qkv_kernel<kKvF16>, dim3(2 * a.n_head + 2 * a.n_kv), dim3(128), 0,
               cs(stream), g);
    launched("ink_qkv");
#endif
}

void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1)
        throw std::invalid_argument("ink_qkv_rows: heads of up to 128 values, 2 to 8 taps");
    if (rows < 1 || rows > kInkRows || !a.at) throw std::invalid_argument("ink_qkv_rows: 1 to kInkRows tokens, positions on the card");
    QkvArgs g{a, 1.0f / std::sqrt((float) ((a.kdyn ? 2 : 1) * a.taps + 1)),   // ink_qkv()'s
              1.0f / std::sqrt((float) ((a.vdyn ? 2 : 1) * a.taps + 1))};
    launch_pdl(a.kvq8   ? ink_qkv_rows_kernel<kKvQ8>
               : a.kvq4 ? ink_qkv_rows_kernel<kKvQ4>
               : a.kv8  ? ink_qkv_rows_kernel<kKvFp8>
                        : ink_qkv_rows_kernel<kKvF16>,
               dim3(2 * a.n_head + 2 * a.n_kv, rows), dim3(128), 0, cs(stream), g, r);
    launched("ink_qkv_rows");
}

void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits,
                 void* stream) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_qkv_win: heads of up to 128 values, 2 to 8 taps, 1 to 8 rows");
#if defined(__HIPCC__)
    if (a.kv8) throw std::logic_error("ink_qkv_win: no FP8 caches under HIP");
    const int kv = a.n_kv * a.dim;
    InkConv ck, cv;
    ck.x = a.kraw, ck.state = a.kstate, ck.w = a.kw, ck.dyn = a.kdyn, ck.out = a.k, ck.snap = snap_bits ? ksnap : nullptr;
    cv.x = a.vraw, cv.state = a.vstate, cv.w = a.vw, cv.dyn = a.vdyn, cv.out = a.v, cv.snap = snap_bits ? vsnap : nullptr;
    ink_conv_few(ck, cv, kv, a.n_kv, a.taps, rows, stream, snap_stride, snap_bits);
    InkClips c;
    float* xs[4] = {a.q, a.k, a.v, a.r};
    const float* sc[4] = {a.q_scale, nullptr, nullptr, a.r_scale};
    const float thr[4] = {a.qk_thr, a.qk_thr, 0.f, a.rel_thr}, al[4] = {a.alpha, 0.f, 0.f, a.alpha};
    const float fl[4] = {a.floor, 1.f, 1.f, a.floor};
    const int dims[4] = {a.dim, a.dim, a.dim, a.n_rel}, hs[4] = {a.n_head, a.n_kv, a.n_kv, a.n_head};
    for (int j = 0; j < 4; ++j) {
        c.x[j] = xs[j], c.scale[j] = sc[j], c.thr[j] = thr[j], c.alpha[j] = al[j], c.floor[j] = fl[j];
        c.dim[j] = dims[j], c.heads[j] = hs[j];
    }
    c.rms[2] = true;
    c.eps = a.eps;
    c.pos = a.pos;
    c.at = a.at;
    c.rows = rows;
    c.cache[1] = a.keys;
    c.cache[2] = a.vals;
    c.ring = a.ring;
    c.kv8 = a.kv8;
    c.kvq8 = a.kvq8;
    c.kvq4 = a.kvq4;
    clips_hip(c, stream);
#else
    QkvArgs g{a, 1.0f / std::sqrt((float) ((a.kdyn ? 2 : 1) * a.taps + 1)),
              1.0f / std::sqrt((float) ((a.vdyn ? 2 : 1) * a.taps + 1))};
    launch_pdl(a.kvq8  ? ink_qkv_win_kernel<kKvQ8>
               : a.kvq4 ? ink_qkv_win_kernel<kKvQ4>
               : a.kv8 ? ink_qkv_win_kernel<kKvFp8>
                       : ink_qkv_win_kernel<kKvF16>,
               dim3(2 * rows * a.n_head + 2 * a.n_kv), dim3(128), 0, cs(stream), g, rows, ksnap, vsnap, snap_stride,
               snap_bits);
    launched("ink_qkv_win");
#endif
}

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at) {
    if (rows <= 0) return;
    ink_clip_kernel<<<rows * heads, 128, 0, cs(stream)>>>(x, scale, thr, dim, heads, (long long) pos, alpha, floor,
                                                          at);
    launched("ink_clip");
}

void ink_clips(const InkClips& c, void* stream) {
    if (c.rows <= 0) return;
#if defined(__HIPCC__)
    clips_hip(c, stream);
#else
    auto* k = c.kvq8 ? ink_clips_kernel<kKvQ8> : c.kvq4 ? ink_clips_kernel<kKvQ4> : c.kv8 ? ink_clips_kernel<kKvFp8> : ink_clips_kernel<kKvF16>;
    k<<<c.rows * (c.heads[0] + c.heads[1] + c.heads[2] + c.heads[3]), 128, 0, cs(stream)>>>(c);
    launched("ink_clips");
#endif
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ink_head_rms_kernel<<<rows * heads, 128, 0, cs(stream)>>>(x, dim, heads, eps);
    launched("ink_head_rms");
}

void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) {
    if (n == 0) return;
    ink_mul_sigmoid_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(x, gate, n);
    launched("ink_mul_sigmoid");
}

void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    ink_store_ring_kernel<<<grid((size_t) rows * n, 256), 256, 0, cs(stream)>>>(x, (__half*) cache, n,
                                                                                (long long) pos, rows, ring);
    launched("ink_store_ring");
}

void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) {
    if (rows <= 0) return;
    ink_softcap_kernel<<<grid((size_t) rows * n_all, 256), 256, 0, cs(stream)>>>(logits, n_keep, n_all, rows, cap);
    launched("ink_softcap");
}

void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) {
    if (n == 0 || omega == 0.0f) return;
    ink_loopcd_extrap_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(dst, ref, omega, n);
    launched("ink_loopcd_extrap");
}

void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap,
                   size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kConvFew || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add: 2 to 8 taps, 1 to 8 rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    ink_defer_add_kernel<<<grid((size_t) channels, 256), 256, 0, cs(stream)>>>(
        def, dst, prev_w, prev_state, prev_snap, snap_stride, snap_bits, channels, taps, rows, norm);
    launched("ink_defer_add");
}

void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state,
                        int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kInkRows || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add_rows: 2 to 8 taps, 1 to kInkRows rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    ink_defer_add_rows_kernel<<<dim3(grid((size_t) channels, 256), rows), 256, 0, cs(stream)>>>(
        def, dst, prev_w, prev_state, channels, taps, norm);
    launched("ink_defer_add_rows");
}

void bell_add_ink_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                        const float* hy_def0, const float* hy_def1, float* def_dst, const float* prev_w,
                        float* prev_state, int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kConvFew || taps < 2 || taps > 8)
        throw std::invalid_argument("bell_add_ink_defer: 2 to 8 taps, 1 to 8 rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    bell_add_ink_defer_kernel<<<1, 512, 0, cs(stream)>>>(
        bell, seq, hy_imm, fo, hy_def0, hy_def1, def_dst, prev_w, prev_state, channels, taps, rows, norm);
    launched("bell_add_ink_defer");
}

void bell_add_ink_defer_rows(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                             const float* hy_def0, const float* hy_def1, float* def_dst, const float* prev_w,
                             const InkStateRows& prev_states, int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kInkRows || taps < 2 || taps > 8)
        throw std::invalid_argument("bell_add_ink_defer_rows: 2 to 8 taps, 1 to kInkRows rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    bell_add_ink_defer_rows_kernel<<<1, 512, 0, cs(stream)>>>(
        bell, seq, hy_imm, fo, hy_def0, hy_def1, def_dst, prev_w, prev_states, channels, taps, rows, norm);
    launched("bell_add_ink_defer_rows");
}

void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch,
                            const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                            int rows, void* stream, int count, bool bf16) {
    if (rank >= 128) throw std::invalid_argument("ink_control3_gate: gemv_set() takes products this wide otherwise");
    if (count < 1 || count > 3) throw std::invalid_argument("ink_control3_gate: 1 to 3 controllers");
    if (rows <= 0) return;
    Control3 c{};
    c.count = count;
    for (int j = 0; j < count; ++j) {
        c.cur[j] = cur[j];
        c.msg[j] = msg[j];
        c.ch[j] = ch[j];
        c.gw[j] = gain_w[j];
        c.fw[j] = forget_w[j];
        c.out[j] = out[j];
    }
    if (bf16)
        launch_pdl(ink_control3_gate_kernel<uint16_t>, dim3((n + 7) / 8, rows), dim3(256), 0, cs(stream), c, n, rank);
    else
        launch_pdl(ink_control3_gate_kernel<float>, dim3((n + 7) / 8, rows), dim3(256), 0, cs(stream), c, n, rank);
    launched("ink_control3_gate");
}

void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch,
                       const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                       void* stream, int count, bool bf16) {
    ink_control3_gate_rows(cur, msg, ch, gain_w, forget_w, out, n, rank, 1, stream, count, bf16);
}

void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8,
               const ExpertScales* scales) {
    if (rows <= 0) return;
    if (q8 && n % 32 != 0) throw std::invalid_argument("situ_rows: quantized rows of a multiple of 32");
    launch_pdl(situ_rows_kernel, dim3(grid((size_t) n, 256), rows), dim3(256), 0, cs(stream), gate_up, out, n, beta, lb,
               scales ? *scales : ExpertScales{}, (QB*) q8);
    launched("situ_rows");
}

}  // namespace strata::poly
