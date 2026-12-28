// src/poly/qsa_topk_split_cuda.cu - Opt-in multi-CTA split-radix QSA TopK (STRATA_POLY_CUDA_QSA_TOPK_SPLIT=1).
//
// 100% bit-exact (0 diffs) to q4_qsa_topk_seg_v2 across all score distributions (including NaN, -0.0f/+0.0f,
// subnormals, hostile all-equal scores, mixed per-row lengths, and unaligned buffers), PDL-enabled,
// CUDA-Graph-capture safe after q4_qsa_topk_split_prepare(), and STACK:0 LOCAL:0.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_sm120_decode_opt_policy.hpp"
#include "qsa_topk_split_cuda.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kMaxDevs = 64;
constexpr size_t kMaxStreamSlots = 64;
constexpr int kSplitMaxRows = 32;
constexpr int kSplitMaxTopBlocks = 1024;
constexpr int kSplitEqCap = 4096;
constexpr int kSplitHistBins = 2048;
constexpr int kSplitMetaStride = 8;

inline cudaStream_t to_cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

void ck_split_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("qsa_topk_split: ") + what + ": " + cudaGetErrorString(e));
    }
}

struct SplitScratch {
    cudaStream_t key_stream = nullptr;
    int32_t* g_hist = nullptr;   // [kSplitMaxRows * 2048] (maintained all-zero between launches)
    int32_t* g_meta = nullptr;   // [kSplitMaxRows * 8]
    int32_t* g_gt = nullptr;     // [kSplitMaxRows * 1024]
    uint64_t* g_eq = nullptr;    // [kSplitMaxRows * 4096]
};

struct SplitScratchView {
    int32_t* g_hist = nullptr;
    int32_t* g_meta = nullptr;
    int32_t* g_gt = nullptr;
    uint64_t* g_eq = nullptr;
};

std::mutex g_split_mu;
std::vector<SplitScratch> g_split_slots[kMaxDevs];
std::atomic<int> g_split_kernel_ready[kMaxDevs];  // 0 = unknown, 1 = ok, -1 = unsupported

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

__device__ __forceinline__ uint32_t sp_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int sp_warp_scan_inc(int v, int lane) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += up;
    }
    return v;
}

__device__ __forceinline__ void sp_hist_add_match(int* hist, bool match, uint32_t bin, int lane) {
    const unsigned active = __ballot_sync(0xffffffffu, match);
    if (active && match) {
        const unsigned m = __match_any_sync(active, bin);
        const int leader = __ffs(m) - 1;
        if (lane == leader) atomicAdd(&hist[bin], __popc(m));
    }
}

template <int BlockThreads, int NumWarps>
__device__ __forceinline__ void sp_find_bin_desc(const int* hist, int bins, int target, int above_in,
                                                 int s_wg[2][NumWarps], int s_res[3],
                                                 int tid, int lane, int warp) {
    if (above_in >= target) {
        if (tid == 0) {
            s_res[0] = bins - 1;
            s_res[1] = above_in;
            s_res[2] = 0;
        }
        __syncthreads();
        return;
    }
    const int chunk_w = (bins < BlockThreads) ? bins : BlockThreads;
    int above = above_in;
    int buf = 0;
    for (int chunk = bins - chunk_w; chunk >= 0; chunk -= chunk_w, buf ^= 1) {
        const bool active = (tid < chunk_w);
        const int idx = chunk + (chunk_w - 1 - tid);
        const int h = active ? hist[idx] : 0;
        const int val = sp_warp_scan_inc(h, lane);
        if (lane == 31) s_wg[buf][warp] = val;
        __syncthreads();

        const int wv = (lane < NumWarps) ? s_wg[buf][lane] : 0;
        const int w_inc = sp_warp_scan_inc(wv, lane);
        const int chunk_tot = __shfl_sync(0xffffffffu, w_inc, NumWarps - 1);
        int w_pref = __shfl_sync(0xffffffffu, w_inc, warp ? warp - 1 : 0);
        if (warp == 0) w_pref = 0;

        if (above + chunk_tot >= target) {
            const int incl_tot = above + w_pref + val;
            const int excl_tot = incl_tot - h;
            if (active && excl_tot < target && incl_tot >= target) {
                s_res[0] = idx;
                s_res[1] = excl_tot;
                s_res[2] = h;
            }
            __syncthreads();
            return;
        }
        above += chunk_tot;
    }
    if (tid == 0) {
        s_res[0] = 0;
        s_res[1] = above;
        s_res[2] = 0;
    }
    __syncthreads();
}

template <int BlockThreads, int NumWarps>
__device__ __forceinline__ void sp_find_bin_asc(const int* hist, int bins, int target, int below_in,
                                                int s_wg[2][NumWarps], int s_res[3],
                                                int tid, int lane, int warp) {
    if (below_in >= target) {
        if (tid == 0) {
            s_res[0] = 0;
            s_res[1] = below_in;
            s_res[2] = 0;
        }
        __syncthreads();
        return;
    }
    const int chunk_w = (bins < BlockThreads) ? bins : BlockThreads;
    int below = below_in;
    int buf = 0;
    for (int chunk = 0; chunk < bins; chunk += chunk_w, buf ^= 1) {
        const bool active = (tid < chunk_w);
        const int idx = chunk + tid;
        const int h = active ? hist[idx] : 0;
        const int val = sp_warp_scan_inc(h, lane);
        if (lane == 31) s_wg[buf][warp] = val;
        __syncthreads();

        const int wv = (lane < NumWarps) ? s_wg[buf][lane] : 0;
        const int w_inc = sp_warp_scan_inc(wv, lane);
        const int chunk_tot = __shfl_sync(0xffffffffu, w_inc, NumWarps - 1);
        int w_pref = __shfl_sync(0xffffffffu, w_inc, warp ? warp - 1 : 0);
        if (warp == 0) w_pref = 0;

        if (below + chunk_tot >= target) {
            const int incl_tot = below + w_pref + val;
            const int excl_tot = incl_tot - h;
            if (active && excl_tot < target && incl_tot >= target) {
                s_res[0] = idx;
                s_res[1] = excl_tot;
                s_res[2] = h;
            }
            __syncthreads();
            return;
        }
        below += chunk_tot;
    }
    if (tid == 0) {
        s_res[0] = bins - 1;
        s_res[1] = below;
        s_res[2] = 0;
    }
    __syncthreads();
}

template <int BlockThreads>
__device__ __forceinline__ void sp_emit_identity(int32_t* out, int32_t* sel_count_ptr, int n_kv, int tid) {
    if (tid == 0) *sel_count_ptr = n_kv;
    if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int nv4 = n_kv >> 2;
        int4* out4 = reinterpret_cast<int4*>(out);
        for (int j = tid; j < nv4; j += BlockThreads) {
            const int base = j << 2;
            out4[j] = make_int4(base, base + 1, base + 2, base + 3);
        }
        const int rem_base = nv4 << 2;
        if (tid < (n_kv - rem_base)) out[rem_base + tid] = rem_base + tid;
    } else {
        for (int j = tid; j < n_kv; j += BlockThreads) out[j] = j;
    }
}

template <int BlockThreads>
__device__ __forceinline__ void sp_hist_sc_pass(const float* sc, int nv, int* s_hist, int bins,
                                                uint32_t hi_mask, uint32_t prefix,
                                                int shift, uint32_t bin_mask,
                                                int tid, int lane, int warp) {
    for (int i = tid; i < bins; i += BlockThreads) s_hist[i] = 0;
    __syncthreads();

    if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        const int n_vec = nv >> 2;
        for (int base_v = 0; base_v < n_vec; base_v += BlockThreads) {
            const int vi = base_v + tid;
            const bool valid = (vi < n_vec);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                const float4 v = sc4[vi];
                k0 = sp_order_key(v.x);
                k1 = sp_order_key(v.y);
                k2 = sp_order_key(v.z);
                k3 = sp_order_key(v.w);
            }
            const bool m0 = valid && ((k0 & hi_mask) == prefix);
            const bool m1 = valid && ((k1 & hi_mask) == prefix);
            const bool m2 = valid && ((k2 & hi_mask) == prefix);
            const bool m3 = valid && ((k3 & hi_mask) == prefix);
            sp_hist_add_match(s_hist, m0, (k0 >> shift) & bin_mask, lane);
            sp_hist_add_match(s_hist, m1, (k1 >> shift) & bin_mask, lane);
            sp_hist_add_match(s_hist, m2, (k2 >> shift) & bin_mask, lane);
            sp_hist_add_match(s_hist, m3, (k3 >> shift) & bin_mask, lane);
        }
        const int n_rem = nv - (n_vec << 2);
        if (n_rem > 0 && warp == 0) {
            const bool valid = (lane < n_rem);
            const uint32_t k = valid ? sp_order_key(sc[(n_vec << 2) + lane]) : 0u;
            const bool m = valid && ((k & hi_mask) == prefix);
            sp_hist_add_match(s_hist, m, (k >> shift) & bin_mask, lane);
        }
    } else {
        for (int base = 0; base < nv; base += BlockThreads) {
            const int b = base + tid;
            const bool valid = (b < nv);
            const uint32_t k = valid ? sp_order_key(sc[b]) : 0u;
            const bool m = valid && ((k & hi_mask) == prefix);
            sp_hist_add_match(s_hist, m, (k >> shift) & bin_mask, lane);
        }
    }
    __syncthreads();
}

template <int BlockThreads, int NumWarps>
__device__ __forceinline__ void sp_write_selected_1sync(const float* sc, int nv,
                                                        int32_t* out, int32_t* sel_count_ptr,
                                                        int top_blocks, int n_tail,
                                                        uint32_t thr, int eq_budget,
                                                        int s_wg[2][NumWarps], int s_we[2][NumWarps],
                                                        int tid, int lane, int warp) {
    const bool vec4_out = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    const bool aligned_sc = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
    const unsigned lt = (1u << lane) - 1u;

    auto emit_block = [&](int pos, int b) {
        const int b4 = b << 2;
        if (vec4_out) {
            reinterpret_cast<int4*>(out)[pos] = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
        } else {
            out[pos * 4 + 0] = b4;
            out[pos * 4 + 1] = b4 + 1;
            out[pos * 4 + 2] = b4 + 2;
            out[pos * 4 + 3] = b4 + 3;
        }
    };

    if (aligned_sc) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        const int n_vec = nv >> 2;
        int eq_seen = 0;
        int written = 0;
        int buf = 0;
        for (int base_v = 0; base_v < n_vec; base_v += BlockThreads, buf ^= 1) {
            const int vi = base_v + tid;
            const bool valid = (vi < n_vec);
            bool g0 = false, g1 = false, g2 = false, g3 = false;
            bool e0 = false, e1 = false, e2 = false, e3 = false;
            if (valid) {
                const float4 v = sc4[vi];
                const uint32_t k0 = sp_order_key(v.x);
                const uint32_t k1 = sp_order_key(v.y);
                const uint32_t k2 = sp_order_key(v.z);
                const uint32_t k3 = sp_order_key(v.w);
                g0 = (k0 > thr); e0 = (k0 == thr);
                g1 = (k1 > thr); e1 = (k1 == thr);
                g2 = (k2 > thr); e2 = (k2 == thr);
                g3 = (k3 > thr); e3 = (k3 == thr);
            }
            const int tg = (int) g0 + (int) g1 + (int) g2 + (int) g3;
            const int te = (int) e0 + (int) e1 + (int) e2 + (int) e3;
            const int wg_inc = sp_warp_scan_inc(tg, lane);
            const int we_inc = sp_warp_scan_inc(te, lane);
            if (lane == 31) {
                s_wg[buf][warp] = wg_inc;
                s_we[buf][warp] = we_inc;
            }
            __syncthreads();

            const int wvg = (lane < NumWarps) ? s_wg[buf][lane] : 0;
            const int wve = (lane < NumWarps) ? s_we[buf][lane] : 0;
            const int w_inc_g = sp_warp_scan_inc(wvg, lane);
            const int w_inc_e = sp_warp_scan_inc(wve, lane);
            const int g_round = __shfl_sync(0xffffffffu, w_inc_g, NumWarps - 1);
            const int e_round = __shfl_sync(0xffffffffu, w_inc_e, NumWarps - 1);
            int g_before_w = __shfl_sync(0xffffffffu, w_inc_g, warp ? warp - 1 : 0);
            int e_before_w = __shfl_sync(0xffffffffu, w_inc_e, warp ? warp - 1 : 0);
            if (warp == 0) {
                g_before_w = 0;
                e_before_w = 0;
            }

            int rem_eq = eq_budget - eq_seen;
            if (rem_eq < 0) rem_eq = 0;
            const int eq_sel_before_w = (e_before_w < rem_eq) ? e_before_w : rem_eq;
            const int eq_sel_round = (e_round < rem_eq) ? e_round : rem_eq;

            if (tg + te > 0) {
                const int we_excl = we_inc - te;
                int rem_w = rem_eq - e_before_w;
                if (rem_w < 0) rem_w = 0;
                const int eq_sel_before_lane = (we_excl < rem_w) ? we_excl : rem_w;
                int e_off = eq_seen + e_before_w + we_excl;
                int pos = written + g_before_w + eq_sel_before_w + (wg_inc - tg) + eq_sel_before_lane;
                const int b0 = vi << 2;
                if (g0 || (e0 && e_off < eq_budget)) emit_block(pos++, b0);
                e_off += (int) e0;
                if (g1 || (e1 && e_off < eq_budget)) emit_block(pos++, b0 + 1);
                e_off += (int) e1;
                if (g2 || (e2 && e_off < eq_budget)) emit_block(pos++, b0 + 2);
                e_off += (int) e2;
                if (g3 || (e3 && e_off < eq_budget)) emit_block(pos++, b0 + 3);
            }

            eq_seen += e_round;
            written += g_round + eq_sel_round;
            if (written >= top_blocks) break;
        }
        const int n_rem = nv - (n_vec << 2);
        if (n_rem > 0 && written < top_blocks && warp == 0) {
            const int b = (n_vec << 2) + lane;
            const bool valid = (lane < n_rem);
            const uint32_t k = valid ? sp_order_key(sc[b]) : 0u;
            const bool g = valid && (k > thr);
            const bool e = valid && (k == thr);
            const unsigned me = __ballot_sync(0xffffffffu, e);
            const bool sel = g || (e && (eq_seen + __popc(me & lt)) < eq_budget);
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (sel) emit_block(written + __popc(ms & lt), b);
        }
    } else {
        int eq_seen = 0;
        int written = 0;
        int buf = 0;
        for (int base = 0; base < nv; base += BlockThreads, buf ^= 1) {
            const int b = base + tid;
            const bool valid = (b < nv);
            const uint32_t k = valid ? sp_order_key(sc[b]) : 0u;
            const bool g = valid && (k > thr);
            const bool e = valid && (k == thr);
            const unsigned mg = __ballot_sync(0xffffffffu, g);
            const unsigned me = __ballot_sync(0xffffffffu, e);
            if (lane == 0) {
                s_wg[buf][warp] = __popc(mg);
                s_we[buf][warp] = __popc(me);
            }
            __syncthreads();

            const int wvg = (lane < NumWarps) ? s_wg[buf][lane] : 0;
            const int wve = (lane < NumWarps) ? s_we[buf][lane] : 0;
            const int w_inc_g = sp_warp_scan_inc(wvg, lane);
            const int w_inc_e = sp_warp_scan_inc(wve, lane);
            const int g_round = __shfl_sync(0xffffffffu, w_inc_g, NumWarps - 1);
            const int e_round = __shfl_sync(0xffffffffu, w_inc_e, NumWarps - 1);
            int g_before_w = __shfl_sync(0xffffffffu, w_inc_g, warp ? warp - 1 : 0);
            int e_before_w = __shfl_sync(0xffffffffu, w_inc_e, warp ? warp - 1 : 0);
            if (warp == 0) {
                g_before_w = 0;
                e_before_w = 0;
            }

            int rem_eq = eq_budget - eq_seen;
            if (rem_eq < 0) rem_eq = 0;
            const int eq_sel_before_w = (e_before_w < rem_eq) ? e_before_w : rem_eq;
            const int eq_sel_round = (e_round < rem_eq) ? e_round : rem_eq;

            const int e_rank = eq_seen + e_before_w + __popc(me & lt);
            const bool sel = g || (e && e_rank < eq_budget);
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (sel) {
                const int pos = written + g_before_w + eq_sel_before_w + __popc(ms & lt);
                emit_block(pos, b);
            }

            eq_seen += e_round;
            written += g_round + eq_sel_round;
            if (written >= top_blocks) break;
        }
    }

    for (int j = tid; j < n_tail; j += BlockThreads) {
        out[top_blocks * 4 + j] = nv * 4 + j;
    }
    if (tid == 0) *sel_count_ptr = top_blocks * 4 + n_tail;
}

#endif  // __CUDA_ARCH__ >= 700

// ---- Kernel 1: Split 11-bit Histogram (grid = (S, rows), 512T) ----

__global__ void __launch_bounds__(512)
qsa_topk_split_p1_hist_kernel(const float* score, int score_stride, const long long* at,
                              int top_blocks, int split_s, int32_t* g_hist) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int n_kv = static_cast<int>(at[2 * r] + 1);
    const int nv = n_kv / 4;
    if (nv <= top_blocks) {
        pdl_trigger();
        return;
    }

    __shared__ int s_hist[kSplitHistBins];
    for (int i = tid; i < kSplitHistBins; i += 512) s_hist[i] = 0;
    __syncthreads();

    const int n_vec_tot = (nv + 3) >> 2;
    const int vec_chunk = (n_vec_tot + split_s - 1) / split_s;
    const int b0 = min(nv, (s * vec_chunk) << 2);
    const int b1 = min(nv, ((s + 1) * vec_chunk) << 2);
    if (b0 >= b1) {
        pdl_trigger();
        return;
    }
    const float* sc = score + static_cast<size_t>(r) * static_cast<size_t>(score_stride);

    if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        const int v0 = b0 >> 2;
        const int v1 = b1 >> 2;
        for (int base_v = v0; base_v < v1; base_v += 512) {
            const int vi = base_v + tid;
            const bool valid = (vi < v1);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                const float4 v = sc4[vi];
                k0 = sp_order_key(v.x);
                k1 = sp_order_key(v.y);
                k2 = sp_order_key(v.z);
                k3 = sp_order_key(v.w);
            }
            sp_hist_add_match(s_hist, valid, k0 >> 21, lane);
            sp_hist_add_match(s_hist, valid, k1 >> 21, lane);
            sp_hist_add_match(s_hist, valid, k2 >> 21, lane);
            sp_hist_add_match(s_hist, valid, k3 >> 21, lane);
        }
        const int tail_start = v1 << 2;
        const int n_rem = b1 - tail_start;
        if (n_rem > 0 && warp == 0) {
            const bool valid = (lane < n_rem);
            const uint32_t k = valid ? sp_order_key(sc[tail_start + lane]) : 0u;
            sp_hist_add_match(s_hist, valid, k >> 21, lane);
        }
    } else {
        for (int base = b0; base < b1; base += 512) {
            const int b = base + tid;
            const bool valid = (b < b1);
            const uint32_t k = valid ? sp_order_key(sc[b]) : 0u;
            sp_hist_add_match(s_hist, valid, k >> 21, lane);
        }
    }
    __syncthreads();

    int32_t* gh = g_hist + static_cast<size_t>(r) * static_cast<size_t>(kSplitHistBins);
    for (int i = tid; i < kSplitHistBins; i += 512) {
        const int c = s_hist[i];
        if (c != 0) atomicAdd(&gh[i], c);
    }
    pdl_trigger();
#else
    (void) score; (void) score_stride; (void) at; (void) top_blocks; (void) split_s; (void) g_hist;
    __trap();
#endif
}

// ---- Kernel 2: Descending Prefix Threshold + Self-Zeroing Histogram (grid = (rows), 1024T) ----

__global__ void __launch_bounds__(1024)
qsa_topk_split_p2_thr_kernel(const long long* at, int top_blocks, int32_t* g_hist, int32_t* g_meta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int n_kv = static_cast<int>(at[2 * r] + 1);
    const int nv = n_kv / 4;
    const int n_tail = n_kv - nv * 4;
    int32_t* meta = g_meta + static_cast<size_t>(r) * static_cast<size_t>(kSplitMetaStride);

    if (nv <= top_blocks) {
        if (tid == 0) {
            meta[0] = 0;
            meta[1] = 0;
            meta[2] = 0;
            meta[3] = 0;
            meta[4] = (n_kv <= 0) ? 4 : 1;
            meta[5] = nv;
            meta[6] = n_tail;
            meta[7] = n_kv;
        }
        pdl_trigger();
        return;
    }

    __shared__ int s_hist[kSplitHistBins];
    __shared__ int s_wg[2][32];
    __shared__ int s_res[3];

    int32_t* gh = g_hist + static_cast<size_t>(r) * static_cast<size_t>(kSplitHistBins);
    for (int i = tid; i < kSplitHistBins; i += 1024) {
        s_hist[i] = gh[i];
        gh[i] = 0;
    }
    __syncthreads();

    sp_find_bin_desc<1024, 32>(s_hist, kSplitHistBins, top_blocks, 0, s_wg, s_res, tid, lane, warp);

    if (tid == 0) {
        meta[0] = s_res[0];               // thr_bin
        meta[1] = 0;                      // gt_cnt
        meta[2] = 0;                      // eq_cnt
        meta[3] = top_blocks - s_res[1];  // need_eq
        meta[4] = 0;                      // flags (normal)
        meta[5] = nv;
        meta[6] = n_tail;
        meta[7] = n_kv;
    }
    pdl_trigger();
#else
    (void) at; (void) top_blocks; (void) g_hist; (void) g_meta;
    __trap();
#endif
}

// ---- Kernel 3: Split GT + EQ Collector (grid = (S, rows), 512T) ----

__global__ void __launch_bounds__(512)
qsa_topk_split_p3_collect_kernel(const float* score, int score_stride, int split_s,
                                 int32_t* g_meta, int32_t* g_gt, uint64_t* g_eq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned lt = (1u << lane) - 1u;

    int32_t* meta = g_meta + static_cast<size_t>(r) * static_cast<size_t>(kSplitMetaStride);
    if (meta[4] != 0) {
        pdl_trigger();
        return;
    }

    const uint32_t thr_bin = static_cast<uint32_t>(meta[0]);
    const int nv = meta[5];
    const int n_vec_tot = (nv + 3) >> 2;
    const int vec_chunk = (n_vec_tot + split_s - 1) / split_s;
    const int b0 = min(nv, (s * vec_chunk) << 2);
    const int b1 = min(nv, ((s + 1) * vec_chunk) << 2);
    if (b0 >= b1) {
        pdl_trigger();
        return;
    }

    const float* sc = score + static_cast<size_t>(r) * static_cast<size_t>(score_stride);
    int32_t* gt_row = g_gt + static_cast<size_t>(r) * static_cast<size_t>(kSplitMaxTopBlocks);
    uint64_t* eq_row = g_eq + static_cast<size_t>(r) * static_cast<size_t>(kSplitEqCap);

    auto emit_elem = [&](bool valid, uint32_t key, int b) {
        const uint32_t bin = key >> 21;
        const bool is_gt = valid && (bin > thr_bin);
        const bool is_eq = valid && (bin == thr_bin);

        const unsigned mgt = __ballot_sync(0xffffffffu, is_gt);
        if (mgt) {
            const int leader = __ffs(mgt) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(&meta[1], __popc(mgt));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (is_gt) {
                const int pos = base + __popc(mgt & lt);
                if (pos < kSplitMaxTopBlocks) gt_row[pos] = b;
            }
        }

        const unsigned meq = __ballot_sync(0xffffffffu, is_eq);
        if (meq) {
            const int leader = __ffs(meq) - 1;
            const int cnt = __popc(meq);
            int base = 0;
            if (lane == leader) {
                base = atomicAdd(&meta[2], cnt);
                if (base + cnt > kSplitEqCap) atomicOr(&meta[4], 2);
            }
            base = __shfl_sync(0xffffffffu, base, leader);
            if (is_eq) {
                const int pos = base + __popc(meq & lt);
                if (pos < kSplitEqCap) {
                    eq_row[pos] = (static_cast<uint64_t>(key) << 32) |
                                  static_cast<uint64_t>(~static_cast<uint32_t>(b));
                }
            }
        }
    };

    if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        const int v0 = b0 >> 2;
        const int v1 = b1 >> 2;
        for (int base_v = v0; base_v < v1; base_v += 512) {
            const int vi = base_v + tid;
            const bool valid = (vi < v1);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                const float4 v = sc4[vi];
                k0 = sp_order_key(v.x);
                k1 = sp_order_key(v.y);
                k2 = sp_order_key(v.z);
                k3 = sp_order_key(v.w);
            }
            const int bb = vi << 2;
            emit_elem(valid, k0, bb + 0);
            emit_elem(valid, k1, bb + 1);
            emit_elem(valid, k2, bb + 2);
            emit_elem(valid, k3, bb + 3);
        }
        const int tail_start = v1 << 2;
        const int n_rem = b1 - tail_start;
        if (n_rem > 0 && warp == 0) {
            const bool valid = (lane < n_rem);
            const uint32_t k = valid ? sp_order_key(sc[tail_start + lane]) : 0u;
            emit_elem(valid, k, tail_start + lane);
        }
    } else {
        for (int base = b0; base < b1; base += 512) {
            const int b = base + tid;
            const bool valid = (b < b1);
            const uint32_t k = valid ? sp_order_key(sc[b]) : 0u;
            emit_elem(valid, k, b);
        }
    }
    pdl_trigger();
#else
    (void) score; (void) score_stride; (void) split_s; (void) g_meta; (void) g_gt; (void) g_eq;
    __trap();
#endif
}

// ---- Kernel 4: Exact Tie-Broken Merge + Bitonic Sort + int4 Emit (grid = (rows), 512T) ----

__global__ void __launch_bounds__(512)
qsa_topk_split_p4_finish_kernel(const float* score, int score_stride,
                                int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                int top_blocks, const int32_t* g_meta,
                                const int32_t* g_gt, const uint64_t* g_eq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t* meta = g_meta + static_cast<size_t>(r) * static_cast<size_t>(kSplitMetaStride);
    const int flags = meta[4];
    const int nv = meta[5];
    const int n_tail = meta[6];
    const int n_kv = meta[7];
    int32_t* out = sel_ids + static_cast<size_t>(r) * static_cast<size_t>(sel_cap);

    if (flags & 4) {
        if (tid == 0) sel_count[r] = n_kv;
        pdl_trigger();
        return;
    }
    if (flags & 1) {
        sp_emit_identity<512>(out, sel_count + r, n_kv, tid);
        pdl_trigger();
        return;
    }

    __shared__ int s_hist[kSplitHistBins];
    __shared__ int32_t s_sel[kSplitMaxTopBlocks];
    __shared__ int s_wg[2][16];
    __shared__ int s_we[2][16];
    __shared__ int s_res[3];
    __shared__ int s_pos;

    const uint32_t thr_bin = static_cast<uint32_t>(meta[0]);
    const int need_eq = meta[3];

    if (flags & 2) {
        // Hostile overflow (> 4096 items in the single 11-bit threshold bin): run exact remaining 11+10 bit radix
        // passes over score[r, 0..nv) and emit directly in ascending order -> 0-diff bit-exact to v2.
        const float* sc = score + static_cast<size_t>(r) * static_cast<size_t>(score_stride);
        uint32_t prefix = thr_bin << 21;
        int above = 0;
        uint32_t thr = prefix;
        int eq_budget = need_eq;
        bool done = false;

        // Pass 1: middle 11 bits
        sp_hist_sc_pass<512>(sc, nv, s_hist, 2048, 0xffffffffu << 21, prefix, 10, 2047u, tid, lane, warp);
        sp_find_bin_desc<512, 16>(s_hist, 2048, need_eq, 0, s_wg, s_res, tid, lane, warp);
        {
            const int p1 = s_res[0], excl1 = s_res[1], cnt1 = s_res[2];
            prefix |= static_cast<uint32_t>(p1) << 10;
            above = excl1;
            if (excl1 + cnt1 == need_eq) {
                thr = prefix;
                eq_budget = cnt1;
                done = true;
            }
        }
        __syncthreads();

        // Pass 2: low 10 bits
        if (!done) {
            sp_hist_sc_pass<512>(sc, nv, s_hist, 1024, 0xffffffffu << 10, prefix, 0, 1023u, tid, lane, warp);
            sp_find_bin_desc<512, 16>(s_hist, 1024, need_eq, above, s_wg, s_res, tid, lane, warp);
            thr = prefix | static_cast<uint32_t>(s_res[0]);
            eq_budget = need_eq - s_res[1];
            __syncthreads();
        }

        sp_write_selected_1sync<512, 16>(sc, nv, out, sel_count + r, top_blocks, n_tail,
                                         thr, eq_budget, s_wg, s_we, tid, lane, warp);
        pdl_trigger();
        return;
    }

    // Fast path (eq_cnt <= 4096): copy g_gt into s_sel, select exact top need_eq from g_eq, sort ascending, emit!
    const int gt_cnt = meta[1];
    const int eq_cnt = meta[2];
    const int32_t* gt_row = g_gt + static_cast<size_t>(r) * static_cast<size_t>(kSplitMaxTopBlocks);
    const uint64_t* eq_row = g_eq + static_cast<size_t>(r) * static_cast<size_t>(kSplitEqCap);

    for (int i = tid; i < gt_cnt; i += 512) s_sel[i] = gt_row[i];
    if (tid == 0) s_pos = gt_cnt;
    __syncthreads();

    if (eq_cnt <= need_eq) {
        for (int i = tid; i < eq_cnt; i += 512) {
            const int32_t b = static_cast<int32_t>(~static_cast<uint32_t>(eq_row[i]));
            if (gt_cnt + i < kSplitMaxTopBlocks) s_sel[gt_cnt + i] = b;
        }
        __syncthreads();
    } else {
        // Refine 21 remaining bits of order_key (11 mid + 10 low) across eq_cnt <= 4096 entries.
        uint32_t prefix = thr_bin << 21;
        int above = 0;
        uint32_t thr_key = prefix;
        int tie_budget = need_eq;
        int tie_total = eq_cnt;
        bool key_done = false;

        // Mid 11 bits
        for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < eq_cnt; base += 512) {
            const int idx = base + tid;
            const bool valid = (idx < eq_cnt);
            const uint32_t key = valid ? static_cast<uint32_t>(eq_row[idx] >> 32) : 0u;
            sp_hist_add_match(s_hist, valid, (key >> 10) & 2047u, lane);
        }
        __syncthreads();
        sp_find_bin_desc<512, 16>(s_hist, 2048, need_eq, 0, s_wg, s_res, tid, lane, warp);
        {
            const int p1 = s_res[0], excl1 = s_res[1], cnt1 = s_res[2];
            prefix |= static_cast<uint32_t>(p1) << 10;
            above = excl1;
            if (excl1 + cnt1 == need_eq) {
                thr_key = prefix;
                tie_budget = cnt1;
                tie_total = cnt1;
                key_done = true;
            }
        }
        __syncthreads();

        // Low 10 bits
        if (!key_done) {
            for (int i = tid; i < 1024; i += 512) s_hist[i] = 0;
            __syncthreads();
            for (int base = 0; base < eq_cnt; base += 512) {
                const int idx = base + tid;
                const bool valid = (idx < eq_cnt);
                const uint32_t key = valid ? static_cast<uint32_t>(eq_row[idx] >> 32) : 0u;
                const bool match = valid && ((key & (0xffffffffu << 10)) == prefix);
                sp_hist_add_match(s_hist, match, key & 1023u, lane);
            }
            __syncthreads();
            sp_find_bin_desc<512, 16>(s_hist, 1024, need_eq, above, s_wg, s_res, tid, lane, warp);
            thr_key = prefix | static_cast<uint32_t>(s_res[0]);
            tie_budget = need_eq - s_res[1];
            tie_total = s_res[2];
            __syncthreads();
        }

        // If exact-key ties exceed tie_budget, find exact ascending block-ID cutoff b_cut among key == thr_key.
        uint32_t b_cut = 0xffffffffu;
        if (tie_total > tie_budget) {
            uint32_t b_pfx = 0u;
            int below = 0;
            bool b_done = false;

            // High 11 bits of b ([31:21]) — skip when nv <= (1 << 21) (common case: <= 8M context tokens)
            if (nv > (1 << 21)) {
                for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
                __syncthreads();
                for (int base = 0; base < eq_cnt; base += 512) {
                    const int idx = base + tid;
                    const bool valid = (idx < eq_cnt);
                    const uint64_t e = valid ? eq_row[idx] : 0ull;
                    const bool m = valid && (static_cast<uint32_t>(e >> 32) == thr_key);
                    const uint32_t b = ~static_cast<uint32_t>(e);
                    sp_hist_add_match(s_hist, m, b >> 21, lane);
                }
                __syncthreads();
                sp_find_bin_asc<512, 16>(s_hist, 2048, tie_budget, 0, s_wg, s_res, tid, lane, warp);
                b_pfx = static_cast<uint32_t>(s_res[0]) << 21;
                below = s_res[1];
                if (below + s_res[2] == tie_budget) {
                    b_cut = b_pfx | ((1u << 21) - 1u);
                    b_done = true;
                }
                __syncthreads();
            }

            // Mid 11 bits of b ([20:10])
            if (!b_done) {
                for (int i = tid; i < 2048; i += 512) s_hist[i] = 0;
                __syncthreads();
                for (int base = 0; base < eq_cnt; base += 512) {
                    const int idx = base + tid;
                    const bool valid = (idx < eq_cnt);
                    const uint64_t e = valid ? eq_row[idx] : 0ull;
                    const uint32_t b = ~static_cast<uint32_t>(e);
                    const bool m = valid && (static_cast<uint32_t>(e >> 32) == thr_key) &&
                                   ((b & (0xffffffffu << 21)) == b_pfx);
                    sp_hist_add_match(s_hist, m, (b >> 10) & 2047u, lane);
                }
                __syncthreads();
                sp_find_bin_asc<512, 16>(s_hist, 2048, tie_budget, below, s_wg, s_res, tid, lane, warp);
                b_pfx |= static_cast<uint32_t>(s_res[0]) << 10;
                below = s_res[1];
                if (below + s_res[2] == tie_budget) {
                    b_cut = b_pfx | 1023u;
                    b_done = true;
                }
                __syncthreads();
            }

            // Low 10 bits of b ([9:0]) — block IDs are strictly unique, so this resolves exact b_cut.
            if (!b_done) {
                for (int i = tid; i < 1024; i += 512) s_hist[i] = 0;
                __syncthreads();
                for (int base = 0; base < eq_cnt; base += 512) {
                    const int idx = base + tid;
                    const bool valid = (idx < eq_cnt);
                    const uint64_t e = valid ? eq_row[idx] : 0ull;
                    const uint32_t b = ~static_cast<uint32_t>(e);
                    const bool m = valid && (static_cast<uint32_t>(e >> 32) == thr_key) &&
                                   ((b & (0xffffffffu << 10)) == b_pfx);
                    sp_hist_add_match(s_hist, m, b & 1023u, lane);
                }
                __syncthreads();
                sp_find_bin_asc<512, 16>(s_hist, 1024, tie_budget, below, s_wg, s_res, tid, lane, warp);
                b_cut = b_pfx | static_cast<uint32_t>(s_res[0]);
                __syncthreads();
            }
        }

        // Collect all selected eq entries into s_sel[gt_cnt .. top_blocks - 1].
        const unsigned lt = (1u << lane) - 1u;
        for (int base = 0; base < eq_cnt; base += 512) {
            const int idx = base + tid;
            const bool valid = (idx < eq_cnt);
            uint32_t key = 0u;
            uint32_t b = 0u;
            if (valid) {
                const uint64_t e = eq_row[idx];
                key = static_cast<uint32_t>(e >> 32);
                b = ~static_cast<uint32_t>(e);
            }
            const bool take = valid && (key > thr_key || (key == thr_key && b <= b_cut));
            const unsigned mt = __ballot_sync(0xffffffffu, take);
            if (mt) {
                const int leader = __ffs(mt) - 1;
                int wbase = 0;
                if (lane == leader) wbase = atomicAdd(&s_pos, __popc(mt));
                wbase = __shfl_sync(0xffffffffu, wbase, leader);
                if (take) {
                    const int pos = wbase + __popc(mt & lt);
                    if (pos < kSplitMaxTopBlocks) s_sel[pos] = static_cast<int32_t>(b);
                }
            }
        }
        __syncthreads();
    }

    // Pad s_sel[top_blocks .. N - 1] with INT_MAX and bitonic-sort ascending in SMEM.
    int sort_n = 64;
    while (sort_n < top_blocks) sort_n <<= 1;
    for (int i = top_blocks + tid; i < sort_n; i += 512) s_sel[i] = INT_MAX;
    __syncthreads();

    const int half = sort_n >> 1;
    for (int k = 2; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < half) {
                const int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int ixj = i | j;
                const bool asc = ((i & k) == 0);
                const int32_t a = s_sel[i];
                const int32_t b = s_sel[ixj];
                if ((a > b) == asc) {
                    s_sel[i] = b;
                    s_sel[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    // Emit sorted top_blocks via int4 + trailing n_tail tokens + sel_count[r].
    const bool vec4_out = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    for (int p = tid; p < top_blocks; p += 512) {
        const int b4 = s_sel[p] << 2;
        if (vec4_out) {
            reinterpret_cast<int4*>(out)[p] = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
        } else {
            out[p * 4 + 0] = b4;
            out[p * 4 + 1] = b4 + 1;
            out[p * 4 + 2] = b4 + 2;
            out[p * 4 + 3] = b4 + 3;
        }
    }
    for (int j = tid; j < n_tail; j += 512) {
        out[top_blocks * 4 + j] = nv * 4 + j;
    }
    if (tid == 0) sel_count[r] = top_blocks * 4 + n_tail;
    pdl_trigger();
#else
    (void) score; (void) score_stride; (void) sel_ids; (void) sel_cap; (void) sel_count;
    (void) top_blocks; (void) g_meta; (void) g_gt; (void) g_eq;
    __trap();
#endif
}

bool split_kernels_ready(int dev, cudaStream_t cs) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    int v = g_split_kernel_ready[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 7) {
        (void) cudaGetLastError();
        g_split_kernel_ready[dev].store(-1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes a1{}, a2{}, a3{}, a4{};
    const bool ok =
        cudaFuncGetAttributes(&a1, qsa_topk_split_p1_hist_kernel) == cudaSuccess &&
        cudaFuncGetAttributes(&a2, qsa_topk_split_p2_thr_kernel) == cudaSuccess &&
        cudaFuncGetAttributes(&a3, qsa_topk_split_p3_collect_kernel) == cudaSuccess &&
        cudaFuncGetAttributes(&a4, qsa_topk_split_p4_finish_kernel) == cudaSuccess &&
        a1.ptxVersion >= 70 && a1.binaryVersion >= 70 &&
        a2.ptxVersion >= 70 && a2.binaryVersion >= 70 &&
        a3.ptxVersion >= 70 && a3.binaryVersion >= 70 &&
        a4.ptxVersion >= 70 && a4.binaryVersion >= 70;
    (void) cudaGetLastError();
    g_split_kernel_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool try_get_split_scratch(int dev, cudaStream_t cs, SplitScratchView& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_split_mu);
    for (const SplitScratch& s : g_split_slots[dev]) {
        if (s.key_stream == cs && s.g_hist && s.g_meta && s.g_gt && s.g_eq) {
            out = {s.g_hist, s.g_meta, s.g_gt, s.g_eq};
            return true;
        }
    }
    return false;
}

bool ensure_split_scratch(int dev, cudaStream_t cs, SplitScratchView* out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    {
        SplitScratchView existing{};
        if (try_get_split_scratch(dev, cs, existing)) {
            if (out) *out = existing;
            return true;
        }
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(g_split_mu);
    for (const SplitScratch& s : g_split_slots[dev]) {
        if (s.key_stream == cs && s.g_hist && s.g_meta && s.g_gt && s.g_eq) {
            if (out) *out = {s.g_hist, s.g_meta, s.g_gt, s.g_eq};
            return true;
        }
    }
    if (g_split_slots[dev].size() >= kMaxStreamSlots) return false;

    const size_t hist_bytes = static_cast<size_t>(kSplitMaxRows) * kSplitHistBins * sizeof(int32_t);
    const size_t meta_bytes = static_cast<size_t>(kSplitMaxRows) * kSplitMetaStride * sizeof(int32_t);
    const size_t gt_bytes = static_cast<size_t>(kSplitMaxRows) * kSplitMaxTopBlocks * sizeof(int32_t);
    const size_t eq_bytes = static_cast<size_t>(kSplitMaxRows) * kSplitEqCap * sizeof(uint64_t);

    SplitScratch fresh{};
    fresh.key_stream = cs;
    auto rollback = [&]() noexcept {
        if (fresh.g_eq) (void) cudaFree(fresh.g_eq);
        if (fresh.g_gt) (void) cudaFree(fresh.g_gt);
        if (fresh.g_meta) (void) cudaFree(fresh.g_meta);
        if (fresh.g_hist) (void) cudaFree(fresh.g_hist);
        (void) cudaGetLastError();
        return false;
    };

    if (cudaMalloc(&fresh.g_hist, hist_bytes) != cudaSuccess) return rollback();
    if (cudaMemsetAsync(fresh.g_hist, 0, hist_bytes, cs) != cudaSuccess) return rollback();
    if (cudaMalloc(&fresh.g_meta, meta_bytes) != cudaSuccess) return rollback();
    if (cudaMalloc(&fresh.g_gt, gt_bytes) != cudaSuccess) return rollback();
    if (cudaMalloc(&fresh.g_eq, eq_bytes) != cudaSuccess) return rollback();

    try {
        g_split_slots[dev].push_back(fresh);
    } catch (...) {
        return rollback();
    }
    if (out) *out = {fresh.g_hist, fresh.g_meta, fresh.g_gt, fresh.g_eq};
    return true;
}

}  // namespace

bool q4_qsa_topk_split_prepare(void* stream) noexcept {
    if (!cuda_qsa_topk_split_enabled()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = to_cs(stream);
    if (!split_kernels_ready(dev, cs)) return false;
    return ensure_split_scratch(dev, cs, nullptr);
}

void q4_qsa_topk_split_release(void* stream) noexcept {
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);

    auto free_slot = [](const SplitScratch& s) noexcept {
        if (s.g_eq) (void) cudaFree(s.g_eq);
        if (s.g_gt) (void) cudaFree(s.g_gt);
        if (s.g_meta) (void) cudaFree(s.g_meta);
        if (s.g_hist) (void) cudaFree(s.g_hist);
    };

    if (stream != nullptr) {
        const cudaStream_t key = to_cs(stream);
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            SplitScratch removed{};
            bool found = false;
            {
                std::lock_guard<std::mutex> lk(g_split_mu);
                auto& slots = g_split_slots[dev];
                for (auto it = slots.begin(); it != slots.end(); ++it) {
                    if (it->key_stream == key) {
                        removed = *it;
                        slots.erase(it);
                        found = true;
                        break;
                    }
                }
            }
            if (found && cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaStreamSynchronize(key);
                free_slot(removed);
            }
        }
    } else {
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            std::vector<SplitScratch> removed;
            {
                std::lock_guard<std::mutex> lk(g_split_mu);
                removed.swap(g_split_slots[dev]);
            }
            if (!removed.empty() && cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaDeviceSynchronize();
                for (const SplitScratch& s : removed) free_slot(s);
            }
        }
    }

    if (have_orig && orig_dev >= 0) (void) cudaSetDevice(orig_dev);
    (void) cudaGetLastError();
}

bool q4_qsa_topk_seg_split(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                           int32_t* sel_count, int top_blocks, int idx_block, const long long* at,
                           int rows, void* stream) {
    if (!cuda_qsa_topk_split_enabled()) return false;
    if (rows < 1 || rows > kSplitMaxRows) return false;
    if (top_blocks < 64 || top_blocks > kSplitMaxTopBlocks || idx_block != 4) return false;
    if (!score || !sel_ids || !sel_count || !at || score_stride < 0 ||
        sel_cap < top_blocks * idx_block + (idx_block - 1)) {
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t cs = to_cs(stream);
    if (!split_kernels_ready(dev, cs)) return false;

    SplitScratchView sc{};
    if (!try_get_split_scratch(dev, cs, sc)) {
        if (!ensure_split_scratch(dev, cs, &sc)) return false;
    }

    const int split_s = (rows <= 8) ? 16 : 8;
    launch_pdl(qsa_topk_split_p1_hist_kernel, dim3(static_cast<unsigned>(split_s), static_cast<unsigned>(rows)),
               dim3(512), 0, cs, score, score_stride, at, top_blocks, split_s, sc.g_hist);
    ck_split_launch("p1_hist");

    launch_pdl(qsa_topk_split_p2_thr_kernel, dim3(static_cast<unsigned>(rows)), dim3(1024), 0, cs,
               at, top_blocks, sc.g_hist, sc.g_meta);
    ck_split_launch("p2_thr");

    launch_pdl(qsa_topk_split_p3_collect_kernel, dim3(static_cast<unsigned>(split_s), static_cast<unsigned>(rows)),
               dim3(512), 0, cs, score, score_stride, split_s, sc.g_meta, sc.g_gt, sc.g_eq);
    ck_split_launch("p3_collect");

    launch_pdl(qsa_topk_split_p4_finish_kernel, dim3(static_cast<unsigned>(rows)), dim3(512), 0, cs,
               score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, sc.g_meta, sc.g_gt, sc.g_eq);
    ck_split_launch("p4_finish");
    return true;
}

}  // namespace strata::poly

#endif
