// src/poly/qwen4_qsa_topk_v2.cu - Single-launch 1024-thread 11-bit radix top-K kernel for q4_qsa_topk_seg.
//
// Default ON on verified sm120-96g-linux under STRATA_CUDA_AUTOTUNE; opt-in on other tiers
// (STRATA_POLY_QSA_TOPK_V2="1"/"true"/"on"/"yes"; set "0" or STRATA_CUDA_AUTOTUNE=0 to roll back).
// Uses 0 B extra global scratch, 11/11/10-bit radix passes (~8.7 KiB static SMEM), __match_any_sync warp histogram
// coalescing (CUDA SM70+), guarded float4 loads / int4 stores, pass skipping when excl + cnt == top_blocks,
// and 1-sync double-buffered prefix emission with exact IEEE float order_key and ascending tie breaking.
//
// HIP, Metal, SYCL, and CUDA < SM70 safely fall back to the legacy q4_qsa_topk_seg_kernel.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_qsa_topk_v2_override{-1};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

__device__ __forceinline__ int q4_shfl_up_i(int v, int delta) {
    return __shfl_up_sync(0xffffffffu, v, delta, WARP);
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int warp_scan_inc(int v, int lane) {
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
        const int up = q4_shfl_up_i(v, o);
        if (lane >= o) v += up;
    }
    return v;
}

// Warp-coalesced histogram update using sm_70+ MATCH.ANY.U32.
// Caller MUST invoke this uniformly across all 32 lanes of the warp.
__device__ __forceinline__ void hist_add_match(int* hist, bool match, uint32_t bin, int lane) {
    const unsigned active = __ballot_sync(0xffffffffu, match);
    if (active && match) {
        const unsigned m = __match_any_sync(active, bin);
        const int leader = __ffs(m) - 1;
        if (lane == leader) atomicAdd(&hist[bin], __popc(m));
    }
}

// Descending prefix search over hist[0..bins-1].
// Requirement: bins either divides BlockThreads evenly (bins < BlockThreads) or is a multiple of BlockThreads.
// Output s_res[0] = winning bin, s_res[1] = excl_count (incl. above_in), s_res[2] = hist[winning bin].
// Uses double-buffered s_wg[2][NumWarps] (1 __syncthreads() per chunk).
template <int BlockThreads, int NumWarps>
__device__ __forceinline__ void find_bin_desc(const int* hist, int bins, int target, int above_in,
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
        const int val = warp_scan_inc(h, lane);
        if (lane == 31) s_wg[buf][warp] = val;
        __syncthreads();

        const int wv = (lane < NumWarps) ? s_wg[buf][lane] : 0;
        const int w_inc = warp_scan_inc(wv, lane);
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

// Fast-exit emit when nv <= top_blocks (n_kv > 0).
template <int BlockThreads>
__device__ __forceinline__ void emit_identity(int32_t* out, int32_t* sel_count_ptr, int n_kv, int tid) {
    if (tid == 0) *sel_count_ptr = n_kv;
    if (((uintptr_t) out & 15u) == 0u) {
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

// 1-sync-per-round double-buffered prefix write with float4 loads and guarded int4 stores.
// Emits selected blocks in exact ascending block index order, followed by tail cells & sel_count.
template <int BlockThreads, int NumWarps>
__device__ __forceinline__ void write_selected_1sync(const float* __restrict__ sc, int nv,
                                                     int32_t* __restrict__ out,
                                                     int32_t* __restrict__ sel_count_ptr,
                                                     int top_blocks, int idx_block, int n_tail,
                                                     uint32_t thr, int eq_budget,
                                                     int s_wg[2][NumWarps], int s_we[2][NumWarps],
                                                     int tid, int lane, int warp) {
    const bool vec4_out = (idx_block == 4) && (((uintptr_t) out & 15u) == 0u);
    const bool aligned_sc = (((uintptr_t) sc & 15u) == 0u);
    const unsigned lt = (1u << lane) - 1u;

    auto emit_block = [&](int pos, int b) {
        if (vec4_out) {
            const int b4 = b << 2;
            reinterpret_cast<int4*>(out)[pos] = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
        } else {
            const int wpos = pos * idx_block;
            const int base = b * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos + c] = base + c;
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
                const uint32_t k0 = order_key(v.x);
                const uint32_t k1 = order_key(v.y);
                const uint32_t k2 = order_key(v.z);
                const uint32_t k3 = order_key(v.w);
                g0 = (k0 > thr); e0 = (k0 == thr);
                g1 = (k1 > thr); e1 = (k1 == thr);
                g2 = (k2 > thr); e2 = (k2 == thr);
                g3 = (k3 > thr); e3 = (k3 == thr);
            }
            const int tg = (int) g0 + (int) g1 + (int) g2 + (int) g3;
            const int te = (int) e0 + (int) e1 + (int) e2 + (int) e3;
            const int wg_inc = warp_scan_inc(tg, lane);
            const int we_inc = warp_scan_inc(te, lane);
            if (lane == 31) {
                s_wg[buf][warp] = wg_inc;
                s_we[buf][warp] = we_inc;
            }
            __syncthreads();

            const int wvg = (lane < NumWarps) ? s_wg[buf][lane] : 0;
            const int wve = (lane < NumWarps) ? s_we[buf][lane] : 0;
            const int w_inc_g = warp_scan_inc(wvg, lane);
            const int w_inc_e = warp_scan_inc(wve, lane);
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
            const uint32_t k = valid ? order_key(sc[b]) : 0u;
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
            const uint32_t k = valid ? order_key(sc[b]) : 0u;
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
            const int w_inc_g = warp_scan_inc(wvg, lane);
            const int w_inc_e = warp_scan_inc(wve, lane);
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
        out[top_blocks * idx_block + j] = nv * idx_block + j;
    }
    if (tid == 0) *sel_count_ptr = top_blocks * idx_block + n_tail;
}

// Single-CTA histogram pass over sc[0..nv) filtered by (k & hi_mask) == prefix.
// Uses float4 loads when sc is 16B-aligned and __match_any_sync warp aggregation.
template <int BlockThreads>
__device__ __forceinline__ void hist_sc_pass(const float* __restrict__ sc, int nv,
                                             int* s_hist, int bins,
                                             uint32_t hi_mask, uint32_t prefix,
                                             int shift, uint32_t bin_mask,
                                             int tid, int lane, int warp) {
    for (int i = tid; i < bins; i += BlockThreads) s_hist[i] = 0;
    __syncthreads();

    if (((uintptr_t) sc & 15u) == 0u) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        const int n_vec = nv >> 2;
        for (int base_v = 0; base_v < n_vec; base_v += BlockThreads) {
            const int vi = base_v + tid;
            const bool valid = (vi < n_vec);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                const float4 v = sc4[vi];
                k0 = order_key(v.x);
                k1 = order_key(v.y);
                k2 = order_key(v.z);
                k3 = order_key(v.w);
            }
            const bool m0 = valid && ((hi_mask == 0u) || ((k0 & hi_mask) == prefix));
            const bool m1 = valid && ((hi_mask == 0u) || ((k1 & hi_mask) == prefix));
            const bool m2 = valid && ((hi_mask == 0u) || ((k2 & hi_mask) == prefix));
            const bool m3 = valid && ((hi_mask == 0u) || ((k3 & hi_mask) == prefix));
            hist_add_match(s_hist, m0, (k0 >> shift) & bin_mask, lane);
            hist_add_match(s_hist, m1, (k1 >> shift) & bin_mask, lane);
            hist_add_match(s_hist, m2, (k2 >> shift) & bin_mask, lane);
            hist_add_match(s_hist, m3, (k3 >> shift) & bin_mask, lane);
        }
        const int n_rem = nv - (n_vec << 2);
        if (n_rem > 0 && warp == 0) {
            const bool valid = (lane < n_rem);
            const uint32_t k = valid ? order_key(sc[(n_vec << 2) + lane]) : 0u;
            const bool m = valid && ((hi_mask == 0u) || ((k & hi_mask) == prefix));
            hist_add_match(s_hist, m, (k >> shift) & bin_mask, lane);
        }
    } else {
        for (int base = 0; base < nv; base += BlockThreads) {
            const int b = base + tid;
            const bool valid = (b < nv);
            const uint32_t k = valid ? order_key(sc[b]) : 0u;
            const bool m = valid && ((hi_mask == 0u) || ((k & hi_mask) == prefix));
            hist_add_match(s_hist, m, (k >> shift) & bin_mask, lane);
        }
    }
    __syncthreads();
}

#endif  // __CUDA_ARCH__ >= 700

// Single-launch <<<rows, 1024>>>, 0 extra global scratch, 11/11/10-bit radix (2048/2048/1024 bins, ~8.7 KiB static SMEM).
__global__ void __launch_bounds__(1024)
q4_qsa_topk_seg_1024t_11b_kernel(const float* __restrict__ score, int score_stride,
                                 int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                                 int top_blocks, int idx_block, const long long* __restrict__ at) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int kTopBits = 11;
    constexpr int kTopBins = 1 << kTopBits;
    constexpr int kTopShift = 32 - kTopBits;
    constexpr int kMidBits = 11;
    constexpr int kMidBins = 1 << kMidBits;
    constexpr int kMidShift = 10;
    constexpr uint32_t kMidMask = (uint32_t) (kMidBins - 1);
    constexpr uint32_t kTopHiMask = 0xffffffffu << kTopShift;
    constexpr uint32_t kLowHiMask = 0xffffffffu << 10;

    __shared__ int s_hist[kTopBins];
    __shared__ int s_wg[2][32];
    __shared__ int s_we[2][32];
    __shared__ int s_res[3];

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int n_kv = (int) (at[2 * qi] + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (n_kv <= 0) {
            if (tid == 0) sel_count[qi] = n_kv;
            return;
        }
        emit_identity<1024>(out, sel_count + qi, n_kv, tid);
        return;
    }
    if (top_blocks <= 0) {
        for (int j = tid; j < n_tail; j += 1024) out[j] = nv * idx_block + j;
        if (tid == 0) sel_count[qi] = n_tail;
        return;
    }

    const float* sc = score + (size_t) qi * (size_t) score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    uint32_t thr = 0u;
    int eq_budget = 0;
    bool done = false;

    // Pass 0: top 11 bits
    hist_sc_pass<1024>(sc, nv, s_hist, kTopBins, 0u, 0u, kTopShift, (uint32_t) (kTopBins - 1), tid, lane, warp);
    find_bin_desc<1024, 32>(s_hist, kTopBins, top_blocks, 0, s_wg, s_res, tid, lane, warp);
    {
        const int p0 = s_res[0], excl0 = s_res[1], cnt0 = s_res[2];
        prefix = (uint32_t) p0 << kTopShift;
        above = excl0;
        if (excl0 + cnt0 == top_blocks) {
            thr = prefix;
            eq_budget = cnt0;
            done = true;
        }
    }
    __syncthreads();

    // Pass 1: middle 11 bits
    if (!done) {
        hist_sc_pass<1024>(sc, nv, s_hist, kMidBins, kTopHiMask, prefix, kMidShift, kMidMask, tid, lane, warp);
        find_bin_desc<1024, 32>(s_hist, kMidBins, top_blocks, above, s_wg, s_res, tid, lane, warp);
        const int p1 = s_res[0], excl1 = s_res[1], cnt1 = s_res[2];
        prefix |= (uint32_t) p1 << kMidShift;
        above = excl1;
        if (excl1 + cnt1 == top_blocks) {
            thr = prefix;
            eq_budget = cnt1;
            done = true;
        }
        __syncthreads();
    }

    // Pass 2: low 10 bits
    if (!done) {
        hist_sc_pass<1024>(sc, nv, s_hist, 1024, kLowHiMask, prefix, 0, 1023u, tid, lane, warp);
        find_bin_desc<1024, 32>(s_hist, 1024, top_blocks, above, s_wg, s_res, tid, lane, warp);
        const int p2 = s_res[0], excl2 = s_res[1];
        thr = prefix | (uint32_t) p2;
        eq_budget = top_blocks - excl2;
        __syncthreads();
    }

    write_selected_1sync<1024, 32>(sc, nv, out, sel_count + qi, top_blocks, idx_block, n_tail,
                                   thr, eq_budget, s_wg, s_we, tid, lane, warp);
#else
    (void) score;
    (void) score_stride;
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) at;
    __trap();
#endif
}

bool topk_v2_kernel_ready(void* stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        auto warn_capture_skip = []() noexcept {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[poly] QSA topk v2: skipped inside CUDA Graph capture before prepare; "
                             "call q4_qsa_topk_v2_prepare() outside capture\n");
            }
        };
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(cs(stream), &cap);
        if (cap_err != cudaSuccess) {
            (void) cudaGetLastError();
            if (cap_err == cudaErrorStreamCaptureUnsupported ||
                cap_err == cudaErrorStreamCaptureImplicit ||
                cap_err == cudaErrorStreamCaptureInvalidated) {
                warn_capture_skip();
            }
            return false;
        }
        if (cap != cudaStreamCaptureStatusNone) {
            warn_capture_skip();
            return false;
        }

        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (maj < 7) {
            ready[dev].store(-1, std::memory_order_release);
            return false;
        }
        cudaFuncAttributes fa{};
        const cudaError_t e = cudaFuncGetAttributes(&fa, q4_qsa_topk_seg_1024t_11b_kernel);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            if (e == cudaErrorStreamCaptureUnsupported ||
                e == cudaErrorStreamCaptureImplicit ||
                e == cudaErrorStreamCaptureInvalidated) {
                warn_capture_skip();
                return false;
            }
            ready[dev].store(-1, std::memory_order_release);
            return false;
        }
        v = (fa.ptxVersion >= 70 && fa.binaryVersion >= 70) ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

}  // namespace

bool parse_qsa_topk_v2_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            const char la = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            if (la != *b) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "yes") || eq_ci(raw, "on");
}

bool qsa_topk_v2_enabled() noexcept {
    const int ov = g_qsa_topk_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const bool tier_default = cuda_detail::active_cuda_tier_defaults().cuda_qsa_topk_v2;
#else
    const bool tier_default = false;
#endif
    return cuda_detail::resolve_cuda_qsa_topk_v2_enabled(
        strata::poly::env::env_nonempty_str("STRATA_POLY_QSA_TOPK_V2"), tier_default);
}

void q4_qsa_topk_v2_override(int mode) noexcept {
    g_qsa_topk_v2_override.store(mode, std::memory_order_relaxed);
}

bool q4_qsa_topk_v2_prepare(void* stream) noexcept {
    return topk_v2_kernel_ready(stream);
}

bool q4_qsa_topk_seg_v2(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                        int top_blocks, int idx_block, const long long* at, int rows, void* stream) {
    if (rows <= 0 || rows > kQsaSegMaxRows) return false;
    if (!score || !sel_ids || !sel_count || !at) return false;
    if (score_stride < 0 || sel_cap <= 0 || top_blocks < 0 || idx_block <= 0) return false;
    if (!topk_v2_kernel_ready(stream)) return false;
    q4_qsa_topk_seg_1024t_11b_kernel<<<rows, 1024, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, at);
    launched("q4_qsa_topk_seg_v2");
    return true;
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_topk_v2_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(q4_qsa_topk_seg_1024t_11b_kernel));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !METAL && !SYCL && !HIP
