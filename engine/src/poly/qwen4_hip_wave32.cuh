// src/poly/qwen4_hip_wave32.cuh - Modular AMD HIP Wave32 QSA, Top-K, and Router kernels.
//
// Included inside namespace strata::poly anonymous namespace in qwen4.cu under
// #if defined(STRATA_USE_HIP) || defined(__HIPCC__). Delegates all GFX11 raw-buffer
// MALL/GL2 bypass I/O to shared hip_mall_io.cuh (zero duplicated AMDGCN builtins).
#pragma once

using q4_buf_rsrc_t = strata::poly::hip_mall::rsrc_t;

__device__ __forceinline__ q4_buf_rsrc_t q4_make_buf_rsrc(const void* wave_uniform_base) {
    return strata::poly::hip_mall::make_rsrc(wave_uniform_base);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ uint4 q4_buf_ld_u4(q4_buf_rsrc_t r, uint32_t off) {
    return strata::poly::hip_mall::ld_b128<AUX>(r, off);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ uint16_t q4_buf_ld_u16(q4_buf_rsrc_t r, uint32_t off) {
    return strata::poly::hip_mall::ld_b16<AUX>(r, off);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ float q4_buf_ld_f32(q4_buf_rsrc_t r, uint32_t off) {
    return strata::poly::hip_mall::ld_f32<AUX>(r, off);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ void q4_buf_st_f32(q4_buf_rsrc_t r, uint32_t off, float x) {
    strata::poly::hip_mall::st_f32<AUX>(r, off, x);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ float4 q4_buf_ld_f4(q4_buf_rsrc_t r, uint32_t off) {
    return strata::poly::hip_mall::ld_f4<AUX>(r, off);
}

template <int AUX = strata::poly::hip_mall::kCached>
__device__ __forceinline__ void q4_buf_st_f4(q4_buf_rsrc_t r, uint32_t off, float4 x) {
    strata::poly::hip_mall::st_f4<AUX>(r, off, x);
}

__device__ __forceinline__ void q4_warp_sum2(float& a, float& b) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    a += q4_xor_lane_f(a, 1);  b += q4_xor_lane_f(b, 1);
    a += q4_xor_lane_f(a, 2);  b += q4_xor_lane_f(b, 2);
    a += q4_xor_lane_f(a, 4);  b += q4_xor_lane_f(b, 4);
    a += q4_xor_lane_f(a, 8);  b += q4_xor_lane_f(b, 8);
    a += q4_xor_lane_f(a, 16); b += q4_xor_lane_f(b, 16);
#else
    a = warp_sum(a); b = warp_sum(b);
#endif
}

__device__ __forceinline__ void q4_warp_sum4(float& a, float& b, float& c, float& d) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    a += q4_xor_lane_f(a, 1);  b += q4_xor_lane_f(b, 1);  c += q4_xor_lane_f(c, 1);  d += q4_xor_lane_f(d, 1);
    a += q4_xor_lane_f(a, 2);  b += q4_xor_lane_f(b, 2);  c += q4_xor_lane_f(c, 2);  d += q4_xor_lane_f(d, 2);
    a += q4_xor_lane_f(a, 4);  b += q4_xor_lane_f(b, 4);  c += q4_xor_lane_f(c, 4);  d += q4_xor_lane_f(d, 4);
    a += q4_xor_lane_f(a, 8);  b += q4_xor_lane_f(b, 8);  c += q4_xor_lane_f(c, 8);  d += q4_xor_lane_f(d, 8);
    a += q4_xor_lane_f(a, 16); b += q4_xor_lane_f(b, 16); c += q4_xor_lane_f(c, 16); d += q4_xor_lane_f(d, 16);
#else
    a = warp_sum(a); b = warp_sum(b); c = warp_sum(c); d = warp_sum(d);
#endif
}

// HIP Wave32 4-blocks/warp (32 blocks/CTA) single-pass small-M QSA block scorer (idx_dim == 128).
// Stages all rows * idx_heads in 8-16 KiB LDS once per 32 blocks (4x fewer CTAs/idx_q loads), streams idx_pool
// with s_clause-3 raw_buffer_load_b128 (AUX=6 slc+dlc for >=1024 blocks), and runs 4-way interleaved DPP warp_sum4
// preserving exact 0-ULP FP summation order vs q4_qsa_score_kernel.
template <int MAX_R, int MAX_H, int AUX>
__global__ void __launch_bounds__(256)
q4_hip_qsa_score_small_4blk_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                                   float* __restrict__ score, int score_stride, int max_blocks,
                                   int rows, int idx_heads, int idx_block, long long pos,
                                   const long long* __restrict__ at) {
    __shared__ __align__(16) float4 sq[MAX_R * MAX_H][32];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_start = (int) blockIdx.x * 32;
    const int b0 = b_start + warp * 4;
    const long long p0 = at ? at[0] : pos;
    const long long nv_max = (p0 + rows) / idx_block;
    const long long nv_min = (p0 + 1) / idx_block;
    const float inv_sqrt_d = rsqrtf(128.0f);

    if ((long long) b_start >= nv_max) {
        const int b_end = min(max_blocks, b_start + 32);
        if (tid < (b_end - b_start)) {
            const int b = b_start + tid;
            for (int t = 0; t < rows; ++t) score[(size_t) t * score_stride + b] = -INFINITY;
        }
        return;
    }

    const int total_q4 = rows * idx_heads * 32;
    for (int idx = tid; idx < total_q4; idx += 256) {
        const int rh = idx >> 5;
        const int l = idx & 31;
        sq[rh][l] = *reinterpret_cast<const float4*>(idx_q + (size_t) rh * 128u + (size_t) l * 4u);
    }
    __syncthreads();

    const q4_buf_rsrc_t r_pool = q4_make_buf_rsrc(idx_pool);
    const uint32_t lane_off = static_cast<uint32_t>(lane) * 16u;

    if (b0 + 3 < max_blocks && (long long) (b0 + 3) < nv_min) {
        const float4 k0 = q4_buf_ld_f4<AUX>(r_pool, static_cast<uint32_t>(b0 + 0) * 512u + lane_off);
        const float4 k1 = q4_buf_ld_f4<AUX>(r_pool, static_cast<uint32_t>(b0 + 1) * 512u + lane_off);
        const float4 k2 = q4_buf_ld_f4<AUX>(r_pool, static_cast<uint32_t>(b0 + 2) * 512u + lane_off);
        const float4 k3 = q4_buf_ld_f4<AUX>(r_pool, static_cast<uint32_t>(b0 + 3) * 512u + lane_off);
        for (int lt = 0; lt < rows; ++lt) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int lh = 0; lh < idx_heads; ++lh) {
                const float4 q4 = sq[lt * idx_heads + lh][lane];
                float d0 = k0.x * q4.x + k0.y * q4.y + k0.z * q4.z + k0.w * q4.w;
                float d1 = k1.x * q4.x + k1.y * q4.y + k1.z * q4.z + k1.w * q4.w;
                float d2 = k2.x * q4.x + k2.y * q4.y + k2.z * q4.z + k2.w * q4.w;
                float d3 = k3.x * q4.x + k3.y * q4.y + k3.z * q4.z + k3.w * q4.w;
                q4_warp_sum4(d0, d1, d2, d3);
                t0 += (d0 > 0.0f ? d0 : 0.0f);
                t1 += (d1 > 0.0f ? d1 : 0.0f);
                t2 += (d2 > 0.0f ? d2 : 0.0f);
                t3 += (d3 > 0.0f ? d3 : 0.0f);
            }
            if (lane == 0) {
                float* dst = score + (size_t) lt * score_stride + b0;
                dst[0] = t0 * inv_sqrt_d;
                dst[1] = t1 * inv_sqrt_d;
                dst[2] = t2 * inv_sqrt_d;
                dst[3] = t3 * inv_sqrt_d;
            }
        }
    } else {
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j;
            if (b >= max_blocks) break;
            if ((long long) b >= nv_max) {
                if (lane == 0) {
                    for (int lt = 0; lt < rows; ++lt) score[(size_t) lt * score_stride + b] = -INFINITY;
                }
                continue;
            }
            const float4 k4 = q4_buf_ld_f4<AUX>(r_pool, static_cast<uint32_t>(b) * 512u + lane_off);
            for (int lt = 0; lt < rows; ++lt) {
                const long long nv = (p0 + lt + 1) / idx_block;
                if (b >= nv) {
                    if (lane == 0) score[(size_t) lt * score_stride + b] = -INFINITY;
                    continue;
                }
                float total = 0.0f;
                for (int lh = 0; lh < idx_heads; ++lh) {
                    const float4 q4 = sq[lt * idx_heads + lh][lane];
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    d = warp_sum(d);
                    total += (d > 0.0f ? d : 0.0f);
                }
                if (lane == 0) score[(size_t) lt * score_stride + b] = total * inv_sqrt_d;
            }
        }
    }
}

// HIP Wave32 1024-thread 3-pass (11+11+10 bit) radix top-k over complete blocks [0, nv) (0-ULP exact to
// q4_qsa_topk_coal_kernel, including ascending lowest-index tie-breaking). Caches up to 16,384 blocks (64K @ ib=4)
// in registers, uses 4-way replicated pass-0 LDS histogram to eliminate FP32 exponent bank-conflict stalls, early-exits
// on exact bucket boundaries, emits zero-barrier sel_mask when tie-free, and writes sel_ids via coalesced expansion.
__global__ void __launch_bounds__(1024)
q4_hip_qsa_topk_coal_1024_kernel(const float* __restrict__ score, int score_stride,
                                 int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                                 int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
                                 uint32_t* __restrict__ sel_mask, int mask_words) {
    constexpr int kThreads = 1024;
    constexpr int kWarps = 32;
    constexpr int kRepsP0 = 4;
    constexpr int kP0Bins = 2048;
    constexpr int kSmemInts = kRepsP0 * kP0Bins;  // 8192 ints = 32 KiB LDS
    __shared__ union {
        int raw[kSmemInts];
        int32_t sel_b[kSmemInts];
    } smem;
    __shared__ int s_warp[kWarps];
    __shared__ int s_we[kWarps];
    __shared__ int s_digit, s_above, s_bincnt;

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids ? (sel_ids + (size_t) qi * sel_cap) : nullptr;
    uint32_t* mask = (sel_mask && mask_words > 0) ? (sel_mask + (size_t) qi * (size_t) mask_words) : nullptr;

    if (nv <= top_blocks) {
        if (sel_count && tid == 0) sel_count[qi] = n_kv;
        if (out) {
            for (int j = tid; j < n_kv; j += kThreads) out[j] = j;
        }
        if (mask) {
            const int total_bits = nv + (n_tail > 0 ? 1 : 0);
            for (int w = tid; w < mask_words; w += kThreads) {
                const int b0 = w << 5;
                uint32_t v = 0u;
                if (b0 + 32 <= total_bits) v = 0xffffffffu;
                else if (b0 < total_bits) v = (1u << (total_bits - b0)) - 1u;
                mask[w] = v;
            }
        }
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    constexpr int kRegMaxRounds = 16;  // 1024 * 16 = 16,384 blocks in registers
    uint32_t rk[kRegMaxRounds];
    const int n_rounds = (nv + kThreads - 1) / kThreads;
    const bool reg_cached = (n_rounds <= kRegMaxRounds);

    for (int i = tid; i < kSmemInts; i += kThreads) smem.raw[i] = 0;
    if (reg_cached) {
        for (int r = 0; r < n_rounds; ++r) {
            const int b = r * kThreads + tid;
            rk[r] = (b < nv) ? order_key(sc[b]) : 0u;
        }
    }
    __syncthreads();

    const int rep_id = warp & (kRepsP0 - 1);
    uint32_t prefix = 0u;
    int above = 0;
    int eq_total = 0;
    bool all_ge = false;

    auto find_bucket = [&](int nbins, bool use_reps) {
        const int bins_per_t = nbins / kThreads;  // 1 or 2
        int c0 = 0, c1 = 0;
        if (bins_per_t == 1) {
            const int bin = nbins - 1 - tid;
            int cnt = smem.raw[bin];
            if (use_reps) {
#pragma unroll
                for (int rp = 1; rp < kRepsP0; ++rp) cnt += smem.raw[rp * kP0Bins + bin];
            }
            c0 = cnt;
        } else {
            const int b_hi = nbins - 1 - (tid * 2);
            const int b_lo = b_hi - 1;
            int h0 = smem.raw[b_hi], h1 = smem.raw[b_lo];
            if (use_reps) {
#pragma unroll
                for (int rp = 1; rp < kRepsP0; ++rp) {
                    h0 += smem.raw[rp * kP0Bins + b_hi];
                    h1 += smem.raw[rp * kP0Bins + b_lo];
                }
            }
            c0 = h0;
            c1 = h1;
        }
        const int local_sum = c0 + c1;
        int val = local_sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = q4_shfl_up_i(val, o);
            if (lane >= o) val += up;
        }
        if (lane == 31) s_warp[warp] = val;
        __syncthreads();
        if (warp == 0) {
            int wv = s_warp[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int up = q4_shfl_up_i(wv, o);
                if (lane >= o) wv += up;
            }
            s_warp[lane] = wv;
        }
        __syncthreads();
        const int w_pref = (warp > 0) ? s_warp[warp - 1] : 0;
        const int excl0 = above + w_pref + val - local_sum;
        if (above >= top_blocks) {
            if (tid == 0) {
                s_digit = nbins - 1;
                s_above = above;
                s_bincnt = 0;
            }
        } else if (bins_per_t == 1) {
            const int incl0 = excl0 + c0;
            if ((excl0 < top_blocks && incl0 >= top_blocks) || (tid == nbins - 1 && incl0 < top_blocks)) {
                s_digit = nbins - 1 - tid;
                s_above = excl0;
                s_bincnt = c0;
            }
        } else {
            const int incl0 = excl0 + c0;
            if (excl0 < top_blocks && incl0 >= top_blocks) {
                s_digit = nbins - 1 - (tid * 2);
                s_above = excl0;
                s_bincnt = c0;
            } else {
                const int incl1 = incl0 + c1;
                if ((incl0 < top_blocks && incl1 >= top_blocks) || (tid * 2 + 1 == nbins - 1 && incl1 < top_blocks)) {
                    s_digit = nbins - 1 - (tid * 2 + 1);
                    s_above = incl0;
                    s_bincnt = c1;
                }
            }
        }
        __syncthreads();
    };

    // Pass 0: top 11 bits [31:21] (2048 bins x 4 reps, no hi_mask branch)
    {
        int* my_hist = smem.raw + rep_id * kP0Bins;
        for (int r = 0; r < n_rounds; ++r) {
            const int b = r * kThreads + tid;
            if (b < nv) {
                const uint32_t k = reg_cached ? rk[r] : order_key(sc[b]);
                atomicAdd(&my_hist[k >> 21], 1);
            }
        }
        __syncthreads();
        find_bucket(2048, true);
        prefix |= ((uint32_t) s_digit << 21);
        above = s_above;
        eq_total = s_bincnt;
        if (above + eq_total == top_blocks) all_ge = true;
    }

    // Pass 1 ([20:10], 2048 bins) & Pass 2 ([9:0], 1024 bins)
    for (int pass = 1; pass < 3 && !all_ge; ++pass) {
        const int shift = (pass == 1) ? 10 : 0;
        const int nbins = (pass == 1) ? 2048 : 1024;
        const uint32_t bmask = (uint32_t) (nbins - 1);
        const uint32_t hi_mask = (pass == 1) ? 0xffe00000u : 0xfffffc00u;
        __syncthreads();
        for (int i = tid; i < nbins; i += kThreads) smem.raw[i] = 0;
        __syncthreads();
        for (int r = 0; r < n_rounds; ++r) {
            const int b = r * kThreads + tid;
            if (b < nv) {
                const uint32_t k = reg_cached ? rk[r] : order_key(sc[b]);
                if ((k & hi_mask) == prefix) atomicAdd(&smem.raw[(k >> shift) & bmask], 1);
            }
        }
        __syncthreads();
        find_bucket(nbins, false);
        prefix |= ((uint32_t) s_digit << shift);
        above = s_above;
        eq_total = s_bincnt;
        if (above + eq_total == top_blocks) all_ge = true;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const bool no_ties = all_ge || (eq_total <= eq_budget);
    const unsigned lt = (1u << lane) - 1u;
    const int tail_w = nv >> 5;
    const uint32_t tail_bit = (n_tail > 0) ? (1u << (nv & 31)) : 0u;

    if (out == nullptr && no_ties) {
        if (mask) {
            for (int r = 0; r < n_rounds; ++r) {
                const int base = r * kThreads;
                const int b = base + tid;
                const uint32_t k = (b < nv) ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
                const bool sel = (b < nv) && (k >= thr);
                const unsigned ms = __ballot_sync(0xffffffffu, sel);
                if (lane == 0) {
                    const int w = (base >> 5) + warp;
                    if (w < mask_words) {
                        uint32_t mw = ms;
                        if (tail_bit != 0u && w == tail_w) mw |= tail_bit;
                        mask[w] = mw;
                    }
                }
            }
            const int zero_start = n_rounds * kWarps;
            for (int w = zero_start + tid; w < mask_words; w += kThreads) mask[w] = 0u;
            if (n_tail > 0 && (nv & (kThreads - 1)) == 0 && tid == 0 && tail_w < mask_words) mask[tail_w] = 1u;
        }
        if (sel_count && tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
        return;
    }

    const bool compact_out = (out != nullptr && top_blocks <= kSmemInts);
    if (compact_out) __syncthreads();

    int eq_seen = 0, written = 0;
    for (int r = 0; r < n_rounds; ++r) {
        const int base = r * kThreads;
        const int b = base + tid;
        const uint32_t k = (b < nv) ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
        bool sel;
        if (no_ties) {
            sel = (b < nv) && (k >= thr);
        } else {
            const bool g = (b < nv) && (k > thr);
            const bool e = (b < nv) && (k == thr);
            const unsigned me = __ballot_sync(0xffffffffu, e);
            if (lane == 0) s_we[warp] = __popc(me);
            __syncthreads();
            if (warp == 0) {
                int wv = s_we[lane];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int up = q4_shfl_up_i(wv, o);
                    if (lane >= o) wv += up;
                }
                s_we[lane] = wv;
            }
            __syncthreads();
            const int e_before = eq_seen + (warp > 0 ? s_we[warp - 1] : 0);
            const int e_round = s_we[kWarps - 1];
            sel = g || (e && e_before + (int) __popc(me & lt) < eq_budget);
            eq_seen += e_round;
        }
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (mask && lane == 0) {
            const int w = (base >> 5) + warp;
            if (w < mask_words) {
                uint32_t mw = ms;
                if (tail_bit != 0u && w == tail_w) mw |= tail_bit;
                mask[w] = mw;
            }
        }
        if (out) {
            if (lane == 0) s_warp[warp] = __popc(ms);
            __syncthreads();
            if (warp == 0) {
                int wv = s_warp[lane];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int up = q4_shfl_up_i(wv, o);
                    if (lane >= o) wv += up;
                }
                s_warp[lane] = wv;
            }
            __syncthreads();
            const int s_before = written + (warp > 0 ? s_warp[warp - 1] : 0);
            const int s_round = s_warp[kWarps - 1];
            if (sel) {
                const int pos_b = s_before + (int) __popc(ms & lt);
                if (compact_out) {
                    smem.sel_b[pos_b] = b;
                } else {
                    int wpos = pos_b * idx_block;
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
                }
            }
            written += s_round;
        }
        if (!no_ties || out) __syncthreads();
    }

    if (compact_out) {
        const int total_cells = top_blocks * idx_block;
        if ((idx_block & (idx_block - 1)) == 0) {
            const int ib_shift = __ffs(idx_block) - 1;
            const int ib_mask = idx_block - 1;
            for (int j = tid; j < total_cells; j += kThreads) {
                out[j] = (smem.sel_b[j >> ib_shift] << ib_shift) | (j & ib_mask);
            }
        } else {
            for (int j = tid; j < total_cells; j += kThreads) {
                const int sb = j / idx_block;
                out[j] = smem.sel_b[sb] * idx_block + (j - sb * idx_block);
            }
        }
    }
    if (mask) {
        const int zero_start = n_rounds * kWarps;
        for (int w = zero_start + tid; w < mask_words; w += kThreads) mask[w] = 0u;
        if (n_tail > 0 && (nv & (kThreads - 1)) == 0 && tid == 0 && tail_w < mask_words) mask[tail_w] = 1u;
    }
    if (out && tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (sel_count && tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Fused 1-launch HIP Wave32 BF16 Router (256 rows) + SharedExpert Gate (1 row) + GL2-coherent last-CTA
// 8-wave parallel Softmax + Top-K + O(1) bitmask PolyMoeGroups.
// 40 CTAs x 256 threads (striped wid = wave * 40 + blk -> 17 CUs x 7 waves, 23 CUs x 6 waves, exact 1 CTA/CU on
// 40-CU Strix Halo, zero 65th tail CTA), streaming slc+dlc (aux=6) raw_buffer_load_b128 on weights, L0-broadcast x
// rotation, and all 8 rows of Softmax + Top-K executed in parallel across the 8 waves of the winning 40th CTA.
template <int MAX_R>
__global__ void __launch_bounds__(256)
q4_hip_router_bf16_shgate_route_kernel(const uint16_t* __restrict__ w_gate,
                                       const uint16_t* __restrict__ w_sh,
                                       const float* __restrict__ x,
                                       float* __restrict__ rl,
                                       float* __restrict__ sg,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ w_out,
                                       unsigned* __restrict__ done_cnt,
                                       PolyMoeGroups* __restrict__ grp_out,
                                       int n_in, int n_used, int rows) {
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = (int) blockIdx.x;
    const int wid = wave * 40 + blk;  // 0..255 gate, 256 sh, 257..319 idle
    const bool active = (wid < 257);
    const bool is_sh = (wid == 256);

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = n_in >> 3;
    const int stride4 = n_in >> 2;
    const bool pow2 = (n8 >= 128) && ((n8 & (n8 - 1)) == 0);
    const int mask = pow2 ? (n8 - 1) : 0;
    const int rot = pow2 ? ((blk * 32) & mask) : 0;

    float acc[MAX_R];
#pragma unroll
    for (int t = 0; t < MAX_R; ++t) acc[t] = 0.0f;

    if (active) {
        const void* w_base = is_sh ? static_cast<const void*>(w_sh) : static_cast<const void*>(w_gate);
        const q4_buf_rsrc_t r_w = q4_make_buf_rsrc(w_base);
        const uint32_t row_off = is_sh ? 0u : static_cast<uint32_t>((size_t) wid * (size_t) n_in * 2u);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        int i = lane;
        for (; i + 96 < n8; i += 128) {
            const int i0 = pow2 ? ((i + 0 + rot) & mask) : (i + 0);
            const int i1 = pow2 ? ((i + 32 + rot) & mask) : (i + 32);
            const int i2 = pow2 ? ((i + 64 + rot) & mask) : (i + 64);
            const int i3 = pow2 ? ((i + 96 + rot) & mask) : (i + 96);
            const uint4 w0 = q4_buf_ld_u4<6>(r_w, row_off + static_cast<uint32_t>(i0) * 16u);
            const uint4 w1 = q4_buf_ld_u4<6>(r_w, row_off + static_cast<uint32_t>(i1) * 16u);
            const uint4 w2 = q4_buf_ld_u4<6>(r_w, row_off + static_cast<uint32_t>(i2) * 16u);
            const uint4 w3 = q4_buf_ld_u4<6>(r_w, row_off + static_cast<uint32_t>(i3) * 16u);
            const float a0 = __uint_as_float(w0.x << 16), a1 = __uint_as_float(w0.x & 0xFFFF0000u);
            const float a2 = __uint_as_float(w0.y << 16), a3 = __uint_as_float(w0.y & 0xFFFF0000u);
            const float a4 = __uint_as_float(w0.z << 16), a5 = __uint_as_float(w0.z & 0xFFFF0000u);
            const float a6 = __uint_as_float(w0.w << 16), a7 = __uint_as_float(w0.w & 0xFFFF0000u);
            const float b0 = __uint_as_float(w1.x << 16), b1 = __uint_as_float(w1.x & 0xFFFF0000u);
            const float b2 = __uint_as_float(w1.y << 16), b3 = __uint_as_float(w1.y & 0xFFFF0000u);
            const float b4 = __uint_as_float(w1.z << 16), b5 = __uint_as_float(w1.z & 0xFFFF0000u);
            const float b6 = __uint_as_float(w1.w << 16), b7 = __uint_as_float(w1.w & 0xFFFF0000u);
            const float c0 = __uint_as_float(w2.x << 16), c1 = __uint_as_float(w2.x & 0xFFFF0000u);
            const float c2 = __uint_as_float(w2.y << 16), c3 = __uint_as_float(w2.y & 0xFFFF0000u);
            const float c4 = __uint_as_float(w2.z << 16), c5 = __uint_as_float(w2.z & 0xFFFF0000u);
            const float c6 = __uint_as_float(w2.w << 16), c7 = __uint_as_float(w2.w & 0xFFFF0000u);
            const float d0 = __uint_as_float(w3.x << 16), d1 = __uint_as_float(w3.x & 0xFFFF0000u);
            const float d2 = __uint_as_float(w3.y << 16), d3 = __uint_as_float(w3.y & 0xFFFF0000u);
            const float d4 = __uint_as_float(w3.z << 16), d5 = __uint_as_float(w3.z & 0xFFFF0000u);
            const float d6 = __uint_as_float(w3.w << 16), d7 = __uint_as_float(w3.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < MAX_R; ++t) {
                if (t < rows) {
                    const float4* xt = x4 + (size_t) t * (size_t) stride4;
                    const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                    const float4 xb0 = xt[2 * i1 + 0], xb1 = xt[2 * i1 + 1];
                    const float4 xc0 = xt[2 * i2 + 0], xc1 = xt[2 * i2 + 1];
                    const float4 xd0 = xt[2 * i3 + 0], xd1 = xt[2 * i3 + 1];
                    float s0 = acc[t], s1 = 0.0f;
                    s0 = fmaf(a0, xa0.x, s0); s1 = fmaf(a1, xa0.y, s1); s0 = fmaf(a2, xa0.z, s0); s1 = fmaf(a3, xa0.w, s1);
                    s0 = fmaf(a4, xa1.x, s0); s1 = fmaf(a5, xa1.y, s1); s0 = fmaf(a6, xa1.z, s0); s1 = fmaf(a7, xa1.w, s1);
                    s0 = fmaf(b0, xb0.x, s0); s1 = fmaf(b1, xb0.y, s1); s0 = fmaf(b2, xb0.z, s0); s1 = fmaf(b3, xb0.w, s1);
                    s0 = fmaf(b4, xb1.x, s0); s1 = fmaf(b5, xb1.y, s1); s0 = fmaf(b6, xb1.z, s0); s1 = fmaf(b7, xb1.w, s1);
                    s0 = fmaf(c0, xc0.x, s0); s1 = fmaf(c1, xc0.y, s1); s0 = fmaf(c2, xc0.z, s0); s1 = fmaf(c3, xc0.w, s1);
                    s0 = fmaf(c4, xc1.x, s0); s1 = fmaf(c5, xc1.y, s1); s0 = fmaf(c6, xc1.z, s0); s1 = fmaf(c7, xc1.w, s1);
                    s0 = fmaf(d0, xd0.x, s0); s1 = fmaf(d1, xd0.y, s1); s0 = fmaf(d2, xd0.z, s0); s1 = fmaf(d3, xd0.w, s1);
                    s0 = fmaf(d4, xd1.x, s0); s1 = fmaf(d5, xd1.y, s1); s0 = fmaf(d6, xd1.z, s0); s1 = fmaf(d7, xd1.w, s1);
                    acc[t] = s0 + s1;
                }
            }
        }
        for (; i < n8; i += 32) {
            const int i0 = pow2 ? ((i + rot) & mask) : i;
            const uint4 wa = q4_buf_ld_u4<6>(r_w, row_off + static_cast<uint32_t>(i0) * 16u);
            const float a0 = __uint_as_float(wa.x << 16), a1 = __uint_as_float(wa.x & 0xFFFF0000u);
            const float a2 = __uint_as_float(wa.y << 16), a3 = __uint_as_float(wa.y & 0xFFFF0000u);
            const float a4 = __uint_as_float(wa.z << 16), a5 = __uint_as_float(wa.z & 0xFFFF0000u);
            const float a6 = __uint_as_float(wa.w << 16), a7 = __uint_as_float(wa.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < MAX_R; ++t) {
                if (t < rows) {
                    const float4* xt = x4 + (size_t) t * (size_t) stride4;
                    const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                    float s = acc[t];
                    s = fmaf(a0, xa0.x, s); s = fmaf(a1, xa0.y, s); s = fmaf(a2, xa0.z, s); s = fmaf(a3, xa0.w, s);
                    s = fmaf(a4, xa1.x, s); s = fmaf(a5, xa1.y, s); s = fmaf(a6, xa1.z, s); s = fmaf(a7, xa1.w, s);
                    acc[t] = s;
                }
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
#pragma unroll
        for (int t = 0; t < MAX_R; ++t) {
            if (t < rows) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) {
                    if (is_sh) {
                        sg[t] = v;
                    } else {
                        __hip_atomic_store(&rl[(size_t) t * 256u + (size_t) wid], v, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
    }

    __shared__ int s_last;
    // Drain all waves' global stores to rl[]/sg[] to GL2 before tid==0 publishes completion via done_cnt.
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0) {
        const unsigned old = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == 39u) {
            __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    // On RDNA3/3.5 WGP (256 threads = 8 waves across 2 CUs), tid==0's ACQ_REL only invalidates CU 0's GL0;
    // every wave must execute an agent-scope acquire fence so CU 1's GL0 never serves stale prior-layer rl[].
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("" ::: "memory");

    // Winning 40th CTA: all 8 waves run Softmax + Top-K in parallel (1 wave/row for rows <= 8) with coalesced
    // L0-cached reads of rl after agent-scope acquire invalidation, followed by O(1) bitmask PolyMoeGroups.
    __shared__ int32_t s_se[MAX_R > 1 ? 64 : 1];
    __shared__ uint32_t s_lo[MAX_R > 1 ? 256 : 1];
    __shared__ uint32_t s_hi[MAX_R > 1 ? 256 : 1];
    if constexpr (MAX_R > 1) {
        if (grp_out != nullptr && rows > 1) {
            s_lo[tid] = 0u;
            s_hi[tid] = 0u;
        }
    }
    if (wave < rows) {
        const int t = wave;
        const float* lg = rl + (size_t) t * 256u;
        float raw[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            raw[k] = lg[lane + (k << 5)];
            mx = fmaxf(mx, raw[k]);
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, q4_xor_lane_f(mx, s));

        float e[8];
        float sm = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            e[k] = expf(raw[k] - mx);
            sm += e[k];
        }
        const float tot = warp_sum(sm);
        const float inv = 1.0f / tot;
        float pick[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = e[k] * inv;
            pick[k] = (p > -INFINITY) ? p : -FLT_MAX;
        }

        float sum = 0.0f;
        float my_w = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float bv = pick[0];
            int bi = lane;
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                const float vk = pick[k];
                const int ik = lane + (k << 5);
                if (vk > bv || (vk == bv && ik < bi)) {
                    bv = vk;
                    bi = ik;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = q4_xor_lane_f(bv, s);
                const int oi = q4_xor_lane_i(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const int at = (bi >= 0 && bi < 256) ? bi : j;
            const float pw = (bv >= 0.0f && isfinite(bv)) ? bv : 0.0f;
            if ((at & 31) == lane) {
                const int slot = at >> 5;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k == slot) pick[k] = -INFINITY;
                }
            }
            sum += pw;
            if (lane == j) {
                my_w = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            const float v = my_w / fmaxf(sum, 6.103515625e-5f);
            const int slot = t * n_used + lane;
            ids[slot] = my_id;
            w_out[slot] = v;
            if constexpr (MAX_R > 1) {
                if (grp_out != nullptr && slot < 64) s_se[slot] = my_id;
            }
        }
    }
    if constexpr (MAX_R > 1) {
        const int count = rows * n_used;
        if (grp_out != nullptr && rows > 1 && count <= 64) {
            __shared__ uint32_t s_mask[2];
            __shared__ uint16_t s_grp[64];
            __shared__ uint16_t s_cnt[64];
            __shared__ uint16_t s_base[64];
            __syncthreads();
            int32_t ex = -1;
            if (tid < count) {
                ex = s_se[tid];
                if (tid < 32) atomicOr(&s_lo[ex], 1u << tid);
                else atomicOr(&s_hi[ex], 1u << (tid - 32));
            }
            __syncthreads();
            int prev = 0, lead = tid, is_lead = 0, cnt = 0;
            if (tid < count) {
                const uint32_t m_lo = s_lo[ex];
                const uint32_t m_hi = s_hi[ex];
                lead = (m_lo != 0u) ? (__ffs(m_lo) - 1) : (32 + __ffs(m_hi) - 1);
                is_lead = (tid == lead) ? 1 : 0;
                prev = (tid < 32) ? __popc(m_lo & ((1u << tid) - 1u))
                                  : (__popc(m_lo) + __popc(m_hi & ((1u << (tid - 32)) - 1u)));
                cnt = __popc(m_lo) + __popc(m_hi);
            }
            const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
            if (wave < 2 && lane == 0) s_mask[wave] = wm;
            __syncthreads();
            const int ng = __popc(s_mask[0]) + __popc(s_mask[1]);
            if (tid == 0) grp_out->n_groups = ng;
            if (is_lead) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                const int g = (wave == 0 ? 0 : __popc(s_mask[0])) + __popc(s_mask[wave] & below);
                s_grp[tid] = static_cast<uint16_t>(g);
                grp_out->grp_expert[g] = ex;
                s_cnt[g] = static_cast<uint16_t>(cnt);
            }
            __syncthreads();
            if (tid < 64) {
                int v = (tid < ng) ? (int) s_cnt[tid] : 0;
                int val = v;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int up = q4_shfl_up_i(val, o);
                    if (lane >= o) val += up;
                }
                if (wave == 0 && lane == 31) s_mask[0] = (uint32_t) val;
                __syncthreads();
                const int off = (wave == 1) ? (int) s_mask[0] : 0;
                const int excl = off + val - v;
                if (tid < ng) {
                    grp_out->grp_start[tid] = static_cast<uint16_t>(excl);
                    s_base[tid] = static_cast<uint16_t>(excl);
                }
                if (tid == ng) grp_out->grp_start[ng] = static_cast<uint16_t>(excl);
            } else {
                __syncthreads();
            }
            if (ng == 64 && tid == 0) grp_out->grp_start[64] = static_cast<uint16_t>(count);
            __syncthreads();
            if (tid < count) {
                const int g = static_cast<int>(s_grp[lead]);
                const int pos = static_cast<int>(s_base[g]) + prev;
                grp_out->ent_slot[pos] = static_cast<uint16_t>(tid);
                grp_out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
            }
        }
    }
}

// Multi-row (rows = 9..32, grp_out == nullptr, e.g. Multi-DFlash2 C=4/6/8) 1-launch fused Router + SharedExpert Gate
// + 8-wave striped Softmax + Top-K. Processes 8 rows/pass with dlc (aux=4) so the 1.05 MiB BF16 router matrix stays
// hot in 4 MiB GL2 across passes 0..3 while bypassing 32 MiB MALL (zero MALL pollution, zero register spilling).
__global__ void __launch_bounds__(256)
q4_hip_router_bf16_shgate_route_chunk8_kernel(const uint16_t* __restrict__ w_gate,
                                              const uint16_t* __restrict__ w_sh,
                                              const float* __restrict__ x,
                                              float* __restrict__ rl,
                                              float* __restrict__ sg,
                                              int32_t* __restrict__ ids,
                                              float* __restrict__ w_out,
                                              unsigned* __restrict__ done_cnt,
                                              int n_in, int n_used, int rows) {
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = (int) blockIdx.x;
    const int wid = wave * 40 + blk;
    const bool active = (wid < 257);
    const bool is_sh = (wid == 256);

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = n_in >> 3;
    const int stride4 = n_in >> 2;
    const bool pow2 = (n8 >= 128) && ((n8 & (n8 - 1)) == 0);
    const int mask = pow2 ? (n8 - 1) : 0;
    const int rot = pow2 ? ((blk * 32) & mask) : 0;

    if (active) {
        const void* w_base = is_sh ? static_cast<const void*>(w_sh) : static_cast<const void*>(w_gate);
        const q4_buf_rsrc_t r_w = q4_make_buf_rsrc(w_base);
        const uint32_t row_off = is_sh ? 0u : static_cast<uint32_t>((size_t) wid * (size_t) n_in * 2u);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        for (int t0 = 0; t0 < rows; t0 += 8) {
            const int tc = min(8, rows - t0);
            float acc[8];
#pragma unroll
            for (int lt = 0; lt < 8; ++lt) acc[lt] = 0.0f;

            int i = lane;
            for (; i + 96 < n8; i += 128) {
                const int i0 = pow2 ? ((i + 0 + rot) & mask) : (i + 0);
                const int i1 = pow2 ? ((i + 32 + rot) & mask) : (i + 32);
                const int i2 = pow2 ? ((i + 64 + rot) & mask) : (i + 64);
                const int i3 = pow2 ? ((i + 96 + rot) & mask) : (i + 96);
                const uint4 w0 = q4_buf_ld_u4<4>(r_w, row_off + static_cast<uint32_t>(i0) * 16u);
                const uint4 w1 = q4_buf_ld_u4<4>(r_w, row_off + static_cast<uint32_t>(i1) * 16u);
                const uint4 w2 = q4_buf_ld_u4<4>(r_w, row_off + static_cast<uint32_t>(i2) * 16u);
                const uint4 w3 = q4_buf_ld_u4<4>(r_w, row_off + static_cast<uint32_t>(i3) * 16u);
                const float a0 = __uint_as_float(w0.x << 16), a1 = __uint_as_float(w0.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(w0.y << 16), a3 = __uint_as_float(w0.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(w0.z << 16), a5 = __uint_as_float(w0.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(w0.w << 16), a7 = __uint_as_float(w0.w & 0xFFFF0000u);
                const float b0 = __uint_as_float(w1.x << 16), b1 = __uint_as_float(w1.x & 0xFFFF0000u);
                const float b2 = __uint_as_float(w1.y << 16), b3 = __uint_as_float(w1.y & 0xFFFF0000u);
                const float b4 = __uint_as_float(w1.z << 16), b5 = __uint_as_float(w1.z & 0xFFFF0000u);
                const float b6 = __uint_as_float(w1.w << 16), b7 = __uint_as_float(w1.w & 0xFFFF0000u);
                const float c0 = __uint_as_float(w2.x << 16), c1 = __uint_as_float(w2.x & 0xFFFF0000u);
                const float c2 = __uint_as_float(w2.y << 16), c3 = __uint_as_float(w2.y & 0xFFFF0000u);
                const float c4 = __uint_as_float(w2.z << 16), c5 = __uint_as_float(w2.z & 0xFFFF0000u);
                const float c6 = __uint_as_float(w2.w << 16), c7 = __uint_as_float(w2.w & 0xFFFF0000u);
                const float d0 = __uint_as_float(w3.x << 16), d1 = __uint_as_float(w3.x & 0xFFFF0000u);
                const float d2 = __uint_as_float(w3.y << 16), d3 = __uint_as_float(w3.y & 0xFFFF0000u);
                const float d4 = __uint_as_float(w3.z << 16), d5 = __uint_as_float(w3.z & 0xFFFF0000u);
                const float d6 = __uint_as_float(w3.w << 16), d7 = __uint_as_float(w3.w & 0xFFFF0000u);
#pragma unroll
                for (int lt = 0; lt < 8; ++lt) {
                    if (lt < tc) {
                        const float4* xt = x4 + (size_t) (t0 + lt) * (size_t) stride4;
                        const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                        const float4 xb0 = xt[2 * i1 + 0], xb1 = xt[2 * i1 + 1];
                        const float4 xc0 = xt[2 * i2 + 0], xc1 = xt[2 * i2 + 1];
                        const float4 xd0 = xt[2 * i3 + 0], xd1 = xt[2 * i3 + 1];
                        float s0 = acc[lt], s1 = 0.0f;
                        s0 = fmaf(a0, xa0.x, s0); s1 = fmaf(a1, xa0.y, s1); s0 = fmaf(a2, xa0.z, s0); s1 = fmaf(a3, xa0.w, s1);
                        s0 = fmaf(a4, xa1.x, s0); s1 = fmaf(a5, xa1.y, s1); s0 = fmaf(a6, xa1.z, s0); s1 = fmaf(a7, xa1.w, s1);
                        s0 = fmaf(b0, xb0.x, s0); s1 = fmaf(b1, xb0.y, s1); s0 = fmaf(b2, xb0.z, s0); s1 = fmaf(b3, xb0.w, s1);
                        s0 = fmaf(b4, xb1.x, s0); s1 = fmaf(b5, xb1.y, s1); s0 = fmaf(b6, xb1.z, s0); s1 = fmaf(b7, xb1.w, s1);
                        s0 = fmaf(c0, xc0.x, s0); s1 = fmaf(c1, xc0.y, s1); s0 = fmaf(c2, xc0.z, s0); s1 = fmaf(c3, xc0.w, s1);
                        s0 = fmaf(c4, xc1.x, s0); s1 = fmaf(c5, xc1.y, s1); s0 = fmaf(c6, xc1.z, s0); s1 = fmaf(c7, xc1.w, s1);
                        s0 = fmaf(d0, xd0.x, s0); s1 = fmaf(d1, xd0.y, s1); s0 = fmaf(d2, xd0.z, s0); s1 = fmaf(d3, xd0.w, s1);
                        s0 = fmaf(d4, xd1.x, s0); s1 = fmaf(d5, xd1.y, s1); s0 = fmaf(d6, xd1.z, s0); s1 = fmaf(d7, xd1.w, s1);
                        acc[lt] = s0 + s1;
                    }
                }
            }
            for (; i < n8; i += 32) {
                const int i0 = pow2 ? ((i + rot) & mask) : i;
                const uint4 wa = q4_buf_ld_u4<4>(r_w, row_off + static_cast<uint32_t>(i0) * 16u);
                const float a0 = __uint_as_float(wa.x << 16), a1 = __uint_as_float(wa.x & 0xFFFF0000u);
                const float a2 = __uint_as_float(wa.y << 16), a3 = __uint_as_float(wa.y & 0xFFFF0000u);
                const float a4 = __uint_as_float(wa.z << 16), a5 = __uint_as_float(wa.z & 0xFFFF0000u);
                const float a6 = __uint_as_float(wa.w << 16), a7 = __uint_as_float(wa.w & 0xFFFF0000u);
#pragma unroll
                for (int lt = 0; lt < 8; ++lt) {
                    if (lt < tc) {
                        const float4* xt = x4 + (size_t) (t0 + lt) * (size_t) stride4;
                        const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                        float s = acc[lt];
                        s = fmaf(a0, xa0.x, s); s = fmaf(a1, xa0.y, s); s = fmaf(a2, xa0.z, s); s = fmaf(a3, xa0.w, s);
                        s = fmaf(a4, xa1.x, s); s = fmaf(a5, xa1.y, s); s = fmaf(a6, xa1.z, s); s = fmaf(a7, xa1.w, s);
                        acc[lt] = s;
                    }
                }
            }
#pragma unroll
            for (int lt = 0; lt < 8; ++lt) {
                if (lt < tc) {
                    const float v = warp_sum(acc[lt]);
                    if (lane == 0) {
                        if (is_sh) {
                            sg[t0 + lt] = v;
                        } else {
                            __hip_atomic_store(&rl[(size_t) (t0 + lt) * 256u + (size_t) wid], v, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
    }

    __shared__ int s_last;
    // Drain all waves' global stores to rl[]/sg[] to GL2 before tid==0 publishes completion via done_cnt.
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0) {
        const unsigned old = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == 39u) {
            __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    // Every wave (both CUs in a WGP) must invalidate its private GL0 before reading rl[].
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("" ::: "memory");

    for (int t = wave; t < rows; t += 8) {
        const float* lg = rl + (size_t) t * 256u;
        float raw[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            raw[k] = lg[lane + (k << 5)];
            mx = fmaxf(mx, raw[k]);
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, q4_xor_lane_f(mx, s));

        float e[8];
        float sm = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            e[k] = expf(raw[k] - mx);
            sm += e[k];
        }
        const float tot = warp_sum(sm);
        const float inv = 1.0f / tot;
        float pick[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = e[k] * inv;
            pick[k] = (p > -INFINITY) ? p : -FLT_MAX;
        }

        float sum = 0.0f;
        float my_w = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float bv = pick[0];
            int bi = lane;
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                const float vk = pick[k];
                const int ik = lane + (k << 5);
                if (vk > bv || (vk == bv && ik < bi)) {
                    bv = vk;
                    bi = ik;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = q4_xor_lane_f(bv, s);
                const int oi = q4_xor_lane_i(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const int at = (bi >= 0 && bi < 256) ? bi : j;
            const float pw = (bv >= 0.0f && isfinite(bv)) ? bv : 0.0f;
            if ((at & 31) == lane) {
                const int slot = at >> 5;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k == slot) pick[k] = -INFINITY;
                }
            }
            sum += pw;
            if (lane == j) {
                my_w = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            const float v = my_w / fmaxf(sum, 6.103515625e-5f);
            const int slot = t * n_used + lane;
            ids[slot] = my_id;
            w_out[slot] = v;
        }
    }
}
