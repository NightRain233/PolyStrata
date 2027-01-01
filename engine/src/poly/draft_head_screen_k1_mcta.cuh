// src/poly/draft_head_screen_k1_mcta.cuh - CUDA Multi-CTA Fast k=1 Select + 128-Warp Exact Rescore Chain.
//
// Included by draft_head_screen.cu inside `namespace strata::poly { namespace {` on CUDA (non-HIP) builds.
// Eliminates the 1-CTA/col bottleneck in `screen_topk_rescore_kernel` when `k == 1 && ncols >= 2 && n_rows >= 32768`:
//   1. screen_k1_pmax_kernel     grid=(8, ncols)  256T: chunk max + chunk argmax + zero d_cnt[col]
//   2. screen_k1_collect_kernel  grid=(8, ncols)  256T: collect c.x >= m - 5.0f (<= 16/chunk -> <= 128/col, deterministic)
//   3. screen_k1_rescore_kernel  grid=(32, ncols) 128T: 4 warps/CTA = 128 warps/col; preloads x_f32 -> xs before pdl_wait()
//   4. screen_k1_pick1_kernel    grid=(ncols)     128T: exact tie-broken argmax over rescored candidates
//
// All 4 kernels are PDL-enabled, CUDA-Graph-capture safe, and target STACK:0 LOCAL:0.
#pragma once

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

struct ScreenK1AuxPtrs {
    float* pmax;       // [ncols * 8]
    int32_t* fb_tok;   // [ncols * 8]
    int32_t* list;     // [ncols * kScreenTopCand]
    float* ex;         // [ncols * kScreenTopCand]
    int32_t* cnt;      // [ncols]
};

inline ScreenK1AuxPtrs screen_k1_aux_ptrs(void* scratch, int64_t tiles, int ncols) noexcept {
    const size_t cand_bytes = (size_t) tiles * (size_t) kScreenTopPer * (size_t) ncols * sizeof(float2);
    const size_t cand_aligned = (cand_bytes + 15u) & ~size_t(15u);
    uint8_t* base = static_cast<uint8_t*>(scratch) + cand_aligned;
    ScreenK1AuxPtrs a{};
    a.pmax = reinterpret_cast<float*>(base);
    a.fb_tok = reinterpret_cast<int32_t*>(a.pmax + (size_t) ncols * 8u);
    a.list = a.fb_tok + (size_t) ncols * 8u;
    a.ex = reinterpret_cast<float*>(a.list + (size_t) ncols * (size_t) kScreenTopCand);
    a.cnt = reinterpret_cast<int32_t*>(a.ex + (size_t) ncols * (size_t) kScreenTopCand);
    return a;
}

__global__ void __launch_bounds__(256)
screen_k1_pmax_kernel(const float2* cand_all, int nc, float* d_pmax, int32_t* d_fb_tok, int32_t* d_cnt) {
    pdl_wait();
    const int sp = (int) blockIdx.x;
    const int col = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    if (sp == 0 && tid == 0) d_cnt[col] = 0;

    const int chunk = (nc + 7) >> 3;
    const int i0 = sp * chunk;
    const int i1 = min(nc, i0 + chunk);
    const float2* cand = cand_all + (size_t) col * (size_t) nc;

    float bm = ninf;
    int bi = 0x7fffffff;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float2 c = sc_ldcg(&cand[i]);
        if (c.x > ninf) {
            const int r = __float_as_int(c.y);
            if (c.x > bm || (c.x == bm && r < bi)) {
                bm = c.x;
                bi = r;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bm || (ov == bm && oi < bi)) {
            bm = ov;
            bi = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if (lane == 0) {
        s_v[warp] = bm;
        s_i[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? s_v[lane] : ninf;
        int wi = (lane < 8) ? s_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            d_pmax[(size_t) col * 8u + (size_t) sp] = wv;
            d_fb_tok[(size_t) col * 8u + (size_t) sp] = wi;
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
screen_k1_collect_kernel(const float2* cand_all, int nc, const float* d_pmax, const int32_t* d_fb_tok,
                         int32_t* d_list, int32_t* d_cnt) {
    pdl_wait();
    const int sp = (int) blockIdx.x;
    const int col = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);

    float m = ninf;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        m = fmaxf(m, d_pmax[(size_t) col * 8u + (size_t) j]);
    }
    if (!(m > ninf)) {
        pdl_trigger();
        return;
    }

    const float lo = m - 5.0f;
    const int chunk = (nc + 7) >> 3;
    const int i0 = sp * chunk;
    const int i1 = min(nc, i0 + chunk);
    const float2* cand = cand_all + (size_t) col * (size_t) nc;
    int32_t* list_col = d_list + (size_t) col * (size_t) kScreenTopCand;

    __shared__ float2 s_cand[64];
    __shared__ int s_hist[16];
    __shared__ int s_pick[16];
    __shared__ int s_wcnt[8];
    __shared__ int s_cnt;
    __shared__ int s_base;
    __shared__ int s_cut;
    __shared__ int s_take;

    if (tid < 16) s_hist[tid] = 0;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int i = i0 + tid; i < i1; i += 256) {
        const float2 c = sc_ldcg(&cand[i]);
        if (c.x > ninf && c.x >= lo) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < 64) s_cand[p] = c;
            int b = static_cast<int>((m - c.x) * 3.2f);
            if (b < 0) b = 0;
            else if (b > 15) b = 15;
            atomicAdd(&s_hist[b], 1);
        }
    }
    __syncthreads();

    const int lcnt = s_cnt;
    if (lcnt == 0) {
        pdl_trigger();
        return;
    }

    if (lcnt <= 16) {
        if (tid == 0) s_base = atomicAdd(&d_cnt[col], lcnt);
        __syncthreads();
        if (tid < lcnt && s_base + tid < kScreenTopCand) {
            list_col[s_base + tid] = __float_as_int(s_cand[tid].y);
        }
    } else if (lcnt <= 64) {
        if (tid == 0) s_base = atomicAdd(&d_cnt[col], 16);
        __syncthreads();
        if (tid < lcnt) {
            const float vx = s_cand[tid].x;
            const int rx = __float_as_int(s_cand[tid].y);
            int rank = 0;
            for (int j = 0; j < lcnt; ++j) {
                const float vj = s_cand[j].x;
                const int rj = __float_as_int(s_cand[j].y);
                rank += (vj > vx) || (vj == vx && rj < rx);
            }
            if (rank < 16 && s_base + rank < kScreenTopCand) {
                list_col[s_base + rank] = rx;
            }
        }
    } else {
        if (tid == 0) {
            int sum = 0;
            int cb = 15;
            for (int b = 0; b < 16; ++b) {
                sum += s_hist[b];
                if (sum >= 16) {
                    cb = b;
                    break;
                }
            }
            s_cut = cb;
            const int fb = d_fb_tok[(size_t) col * 8u + (size_t) sp];
            if (fb < 0x7fffffff) {
                s_pick[0] = fb;
                s_take = 1;
            } else {
                s_take = 0;
            }
        }
        __syncthreads();

        const int cut = s_cut;
        const int fb = (s_take > 0) ? s_pick[0] : -1;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const unsigned lt = (1u << lane) - 1u;

        // Deterministic wave-ordered prefix scan (no warp-race nondeterminism across runs or graph replays).
        auto wave_collect = [&](bool strictly_less) {
            for (int base = i0; base < i1 && s_take < 16; base += 256) {
                const int idx = base + tid;
                bool match = false;
                int r = -1;
                if (idx < i1) {
                    const float2 c = sc_ldcg(&cand[idx]);
                    if (c.x > ninf && c.x >= lo) {
                        int b = static_cast<int>((m - c.x) * 3.2f);
                        if (b < 0) b = 0;
                        else if (b > 15) b = 15;
                        r = __float_as_int(c.y);
                        match = (r != fb) && (strictly_less ? (b < cut) : (b == cut));
                    }
                }
                const unsigned mask = __ballot_sync(0xffffffffu, match);
                if (lane == 0) s_wcnt[warp] = __popc(mask);
                __syncthreads();
                int w_pref = 0;
                int w_tot = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) w_pref += s_wcnt[w];
                    w_tot += s_wcnt[w];
                }
                if (match) {
                    const int pos = s_take + w_pref + __popc(mask & lt);
                    if (pos < 16) s_pick[pos] = r;
                }
                __syncthreads();
                if (tid == 0) s_take = min(16, s_take + w_tot);
                __syncthreads();
            }
        };

        if (cut > 0) wave_collect(/*strictly_less=*/true);
        if (s_take < 16) wave_collect(/*strictly_less=*/false);
        const int taken = min(s_take, 16);
        if (tid == 0) s_base = (taken > 0) ? atomicAdd(&d_cnt[col], taken) : kScreenTopCand;
        __syncthreads();
        if (tid < taken && s_base + tid < kScreenTopCand) {
            list_col[s_base + tid] = s_pick[tid];
        }
    }
    pdl_trigger();
}

template <int N_IN, uint32_t TYPE>
__global__ void __launch_bounds__(128)
screen_k1_rescore_kernel(const uint8_t* __restrict__ head, const float* x_f32,
                         float head_scale, const int32_t* __restrict__ vocab_dev,
                         const int32_t* d_list, const int32_t* d_cnt, float* d_ex) {
    __shared__ __align__(16) float xs[N_IN];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = (int) blockIdx.y;
    const float* xc = x_f32 + (size_t) col * (size_t) N_IN;

    // Preload immutable x_f32[col] into SMEM before pdl_wait() so loads overlap screen_k1_collect_kernel.
    for (int i = tid; i < N_IN; i += 128) xs[i] = xc[i];
    __syncthreads();

    pdl_wait();
    const int n = min(d_cnt[col], kScreenTopCand);
    const int c = (int) blockIdx.x * 4 + warp;
    if (c < n) {
        const float ninf = __int_as_float(0xff800000);
        const int r = d_list[(size_t) col * (size_t) kScreenTopCand + (size_t) c];
        const int64_t src_row = vocab_dev ? (int64_t) vocab_dev[r] : (int64_t) r;
        const float y = rescore_row_f32<N_IN, TYPE>(head, src_row, xs, lane) * head_scale;
        if (lane == 0) d_ex[(size_t) col * (size_t) kScreenTopCand + (size_t) c] = isfinite(y) ? y : ninf;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
screen_k1_pick1_kernel(const int32_t* d_list, const float* d_ex, const int32_t* d_cnt,
                       const int32_t* __restrict__ vocab_dev, float* out_val, int32_t* out_tok) {
    pdl_wait();
    const int col = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    const int n = min(d_cnt[col], kScreenTopCand);
    if (n <= 0) {
        if (tid == 0) {
            if (out_val) out_val[col] = ninf;
            out_tok[col] = vocab_dev ? vocab_dev[0] : 0;
        }
        pdl_trigger();
        return;
    }

    float bv = ninf;
    int br = 0x7fffffff;
    if (tid < n) {
        bv = d_ex[(size_t) col * (size_t) kScreenTopCand + (size_t) tid];
        br = d_list[(size_t) col * (size_t) kScreenTopCand + (size_t) tid];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, br, o);
        if (ov > bv || (ov == bv && oi < br)) {
            bv = ov;
            br = oi;
        }
    }

    __shared__ float s_v[4];
    __shared__ int s_r[4];
    if (lane == 0) {
        s_v[warp] = bv;
        s_r[warp] = br;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 4) ? s_v[lane] : ninf;
        int wr = (lane < 4) ? s_r[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wr, o);
            if (ov > wv || (ov == wv && oi < wr)) {
                wv = ov;
                wr = oi;
            }
        }
        if (lane == 0) {
            const int row_pick = (wr < 0x7fffffff) ? wr : 0;
            if (out_val) out_val[col] = wv;
            out_tok[col] = vocab_dev ? vocab_dev[row_pick] : row_pick;
        }
    }
    pdl_trigger();
}

template <int N_IN>
void dispatch_k1_mcta_rescore(const uint8_t* head, uint32_t src_type, const float* x_f32, int64_t tiles,
                              const float2* cand, void* scratch, int ncols, float head_scale,
                              const int32_t* vocab_dev, float* out_val, int32_t* out_tok, cudaStream_t s) {
    const int nc = (int) (tiles * kScreenTopPer);
    const ScreenK1AuxPtrs aux = screen_k1_aux_ptrs(scratch, tiles, ncols);

    launch_pdl(screen_k1_pmax_kernel, dim3(8u, (unsigned) ncols), dim3(256), 0, s,
               cand, nc, aux.pmax, aux.fb_tok, aux.cnt);
    launch_pdl(screen_k1_collect_kernel, dim3(8u, (unsigned) ncols), dim3(256), 0, s,
               cand, nc, aux.pmax, aux.fb_tok, aux.list, aux.cnt);

    const dim3 rgrid(32u, (unsigned) ncols);
    switch (src_type) {
    case kTypeF32:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeF32>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeF16:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeF16>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeBF16:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeBF16>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeQ8_0:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeQ8_0>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeQ4_K:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeQ4_K>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeQ5_K:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeQ5_K>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeQ6_K:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeQ6_K>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeIQ4_XS:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeIQ4_XS>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    case kTypeNVFP4:
        launch_pdl(screen_k1_rescore_kernel<N_IN, kTypeNVFP4>, rgrid, dim3(128), 0, s,
                   head, x_f32, head_scale, vocab_dev, aux.list, aux.cnt, aux.ex);
        break;
    default:
        throw std::invalid_argument("draft_head_screen_topk k1_mcta: unsupported GGUF type " +
                                    std::to_string(src_type));
    }

    launch_pdl(screen_k1_pick1_kernel, dim3((unsigned) ncols), dim3(128), 0, s,
               aux.list, aux.ex, aux.cnt, vocab_dev, out_val, out_tok);
}

#endif  // !__HIPCC__ && !STRATA_USE_HIP
