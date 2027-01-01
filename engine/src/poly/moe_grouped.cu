// src/poly/moe_grouped.cu - Poly-owned 2-launch fused MoE grouped kernels (STRATA_POLY_MOE_FUSED=1).
//
// Fuses gate + up + SwiGLU + clamp + Q8_1 quantization into poly_gu_fused_kernel (eliminating the global gate/up
// buffer round-trip and separate swiglu_clamp_q8_rows launch), followed by Mode-8 LDS-staged poly_down_lds_kernel.
// Ported cleanly from upstream Strata (iq_kernels.cu) into engine/src/poly/ with 0-byte diff to upstream core:
//   - Split-bank u32 LDS grid staging + branchless SWAR sign negation (iq2_swar_neg) for IQ2_XXS/XS/S
//   - Staged grid + sign-mask LDS tables for IQ3_XXS/S and staged grid for IQ1_S/M
//   - Full support for IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 at n >= 1 on ALL cards (CUDA & wave32 HIP)
//   - 16-warp (NT=512) specialization for Qwen4 2048x512 on sm_89 and sm_120
//   - 16-lane sub-warp down path when n_items == 16 (n_ff == 512 on IQ*/Q2_K/Q3_K/IQ4_XS): 100% active lanes, 0-ULP
#include "moe_grouped_kernels.cuh"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#define STRATA_POLY_Q6K_DOWN_SM120_IMPL 1
#define STRATA_POLY_Q5K_DOWN_SM120_IMPL 1
#endif
#include "moe_q6k_down_sm120.cuh"
#include "moe_q5k_down_sm120.cuh"

namespace strata::poly {
namespace {

using namespace moe_grouped_detail;

std::atomic<int> g_nt512_override{-1};
std::atomic<int> g_force_group_override{-1};
std::atomic<int> g_tiled_override{-1};
std::atomic<int> g_q3_opt_override{-1};
std::atomic<int> g_kquant_nt512_override{-1};

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- Kernel 0: GPU expert deduplication into contiguous group slices (n_tok > 1 && rr <= 512) ----

template <int NT>
__global__ void __launch_bounds__(NT)
poly_moe_group_kernel(const int32_t* ids_, int count, int n_used, PolyMoeGroups* out_) {
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ out = out_;
    constexpr int NW = NT / 32;
    __shared__ int32_t se[NT];
    __shared__ uint32_t s_mask[NW];
    __shared__ uint16_t s_grp[NT];
    __shared__ uint16_t s_cnt[NT];
    __shared__ uint16_t s_base[NT];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    se[tid] = tid < count ? ids[tid] : -1;
    __syncthreads();

    int prev = 0, lead = tid, is_lead = 0;
    const int32_t e = se[tid];
    if (tid < count) {
        for (int k = 0; k < tid; ++k) {
            if (se[k] == e) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        if (prev == 0) {
            is_lead = 1;
            lead = tid;
        }
    }
    const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
    if (lane == 0) s_mask[warp] = wm;
    __syncthreads();

    int ng = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) ng += __popc(s_mask[w]);
    if (tid == 0) out->n_groups = ng;
    if (is_lead) {
        int g = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) {
                g += __popc(s_mask[w]);
            } else if (w == warp) {
                const uint32_t below = lane == 0 ? 0u : ((1u << lane) - 1u);
                g += __popc(s_mask[w] & below);
            }
        }
        s_grp[tid] = static_cast<uint16_t>(g);
        int cnt = 1;
        for (int k = tid + 1; k < count; ++k) {
            if (se[k] == e) ++cnt;
        }
        out->grp_expert[g] = e;
        s_cnt[g] = static_cast<uint16_t>(cnt);
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t acc = 0;
        for (int g = 0; g < ng; ++g) {
            out->grp_start[g] = acc;
            s_base[g] = acc;
            acc = static_cast<uint16_t>(acc + s_cnt[g]);
        }
        out->grp_start[ng] = acc;
    }
    __syncthreads();

    if (tid < count) {
        const int g = static_cast<int>(s_grp[lead]);
        const int pos = static_cast<int>(s_base[g]) + prev;
        out->ent_slot[pos] = static_cast<uint16_t>(tid);
        out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
template <int WIDTH = 32>
__device__ __forceinline__ uint32_t warp_scan_inc(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

// Parallel SMEM-histogram + 2-bucket hot-first tiled grouping (CUDA-only, STRATA_POLY_CUDA_MOE_TILED=1).
// Splits hot experts (count >= TILE_CN) into ceil(count / TILE_CN) work tiles emitted before cold experts
// (1 <= count < TILE_CN), eliminating serial tid==0 prefix loops and hot-expert CTA stragglers.
// Falls back cleanly in-kernel to O(count) dedup + TILE_CN tile split if any expert ID is outside [0, 512).
template <int TILE_CN>
__global__ void __launch_bounds__(512)
poly_moe_group_par_tiled_kernel(const int32_t* ids_, int count, int n_used, PolyMoeGroups* out_) {
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ out = out_;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint16_t s_base[512];
    __shared__ uint16_t s_w_hot_ent[16];
    __shared__ uint16_t s_w_hot_tile[16];
    __shared__ uint16_t s_w_cold_ent[16];
    __shared__ uint16_t s_w_cold_tile[16];
    __shared__ uint32_t s_oob;
    // OOB (>512-expert) fallback scratch (zero aliasing with fast-path SMEM).
    __shared__ int32_t s_e[512];
    __shared__ int32_t s_lead_expert[512];
    __shared__ uint16_t s_grp[512];
    __shared__ uint32_t s_mask[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_cnt[tid] = 0u;
    if (tid == 0) s_oob = 0u;
    __syncthreads();

    int32_t my_e = -1;
    uint32_t my_off = 0u;
    if (tid < count) {
        my_e = ids[tid];
        if (static_cast<uint32_t>(my_e) < 512u) {
            my_off = atomicAdd(&s_cnt[my_e], 1u);
        } else {
            atomicOr(&s_oob, 1u);
        }
    }
    __syncthreads();

    if (s_oob != 0u) {
        s_e[tid] = (tid < count) ? my_e : -1;
        __syncthreads();

        int prev = 0;
        int lead = tid;
        int is_lead = 0;
        if (tid < count) {
            for (int k = 0; k < tid; ++k) {
                if (s_e[k] == my_e) {
                    if (prev == 0) lead = k;
                    ++prev;
                }
            }
            if (prev == 0) {
                is_lead = 1;
                lead = tid;
            }
        }
        const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
        if (lane == 0) s_mask[warp] = wm;
        __syncthreads();

        int ng = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) ng += __popc(s_mask[w]);

        if (is_lead) {
            int g = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < warp) {
                    g += __popc(s_mask[w]);
                } else if (w == warp) {
                    const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                    g += __popc(s_mask[w] & below);
                }
            }
            s_grp[tid] = static_cast<uint16_t>(g);
            int cnt = 1;
            for (int k = tid + 1; k < count; ++k) {
                if (s_e[k] == my_e) ++cnt;
            }
            s_cnt[g] = static_cast<uint32_t>(cnt);
            s_lead_expert[g] = my_e;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t tile = 0u;
            uint32_t acc = 0u;
            for (int g = 0; g < ng; ++g) {
                const uint32_t cg = s_cnt[g];
                if (cg < static_cast<uint32_t>(TILE_CN)) continue;
                s_base[g] = static_cast<uint16_t>(acc);
                const uint32_t nt = (cg + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
                for (uint32_t k = 0u; k < nt; ++k) {
                    out->grp_expert[tile] = s_lead_expert[g];
                    out->grp_start[tile] = static_cast<uint16_t>(acc + k * static_cast<uint32_t>(TILE_CN));
                    ++tile;
                }
                acc += cg;
            }
            for (int g = 0; g < ng; ++g) {
                const uint32_t cg = s_cnt[g];
                if (cg == 0u || cg >= static_cast<uint32_t>(TILE_CN)) continue;
                s_base[g] = static_cast<uint16_t>(acc);
                out->grp_expert[tile] = s_lead_expert[g];
                out->grp_start[tile] = static_cast<uint16_t>(acc);
                ++tile;
                acc += cg;
            }
            out->grp_start[tile] = static_cast<uint16_t>(acc);
            out->n_groups = static_cast<int32_t>(tile);
        }
        __syncthreads();

        if (tid < count) {
            const int g = static_cast<int>(s_grp[lead]);
            const int pos = static_cast<int>(s_base[g]) + prev;
            out->ent_slot[pos] = static_cast<uint16_t>(tid);
            out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
        }
        return;
    }

    const uint32_t c = s_cnt[tid];
    const uint32_t nt = (c + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
    const bool is_hot = (c >= static_cast<uint32_t>(TILE_CN));
    const bool is_cold = (c > 0u && c < static_cast<uint32_t>(TILE_CN));

    const uint32_t c_hot = is_hot ? c : 0u;
    const uint32_t nt_hot = is_hot ? nt : 0u;
    const uint32_t c_cold = is_cold ? c : 0u;
    const uint32_t nt_cold = is_cold ? 1u : 0u;

    const uint32_t inc_hot_ent = warp_scan_inc<32>(c_hot, lane);
    const uint32_t inc_hot_tile = warp_scan_inc<32>(nt_hot, lane);
    const uint32_t inc_cold_ent = warp_scan_inc<32>(c_cold, lane);
    const uint32_t inc_cold_tile = warp_scan_inc<32>(nt_cold, lane);

    if (lane == 31) {
        s_w_hot_ent[warp] = static_cast<uint16_t>(inc_hot_ent);
        s_w_hot_tile[warp] = static_cast<uint16_t>(inc_hot_tile);
        s_w_cold_ent[warp] = static_cast<uint16_t>(inc_cold_ent);
        s_w_cold_tile[warp] = static_cast<uint16_t>(inc_cold_tile);
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t w_he = (lane < 16) ? static_cast<uint32_t>(s_w_hot_ent[lane]) : 0u;
        const uint32_t w_ht = (lane < 16) ? static_cast<uint32_t>(s_w_hot_tile[lane]) : 0u;
        const uint32_t w_ce = (lane < 16) ? static_cast<uint32_t>(s_w_cold_ent[lane]) : 0u;
        const uint32_t w_ct = (lane < 16) ? static_cast<uint32_t>(s_w_cold_tile[lane]) : 0u;

        const uint32_t p_he = warp_scan_inc<16>(w_he, lane);
        const uint32_t p_ht = warp_scan_inc<16>(w_ht, lane);
        const uint32_t p_ce = warp_scan_inc<16>(w_ce, lane);
        const uint32_t p_ct = warp_scan_inc<16>(w_ct, lane);

        if (lane < 16) {
            s_w_hot_ent[lane] = static_cast<uint16_t>(p_he);
            s_w_hot_tile[lane] = static_cast<uint16_t>(p_ht);
            s_w_cold_ent[lane] = static_cast<uint16_t>(p_ce);
            s_w_cold_tile[lane] = static_cast<uint16_t>(p_ct);
        }
    }
    __syncthreads();

    const uint32_t tot_hot_ent = static_cast<uint32_t>(s_w_hot_ent[15]);
    const uint32_t tot_hot_tiles = static_cast<uint32_t>(s_w_hot_tile[15]);

    if (is_hot) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_hot_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_hot_tile[warp - 1]) : 0u;
        const uint32_t base_ent_hot = w_base_ent + (inc_hot_ent - c_hot);
        const uint32_t base_tile_hot = w_base_tile + (inc_hot_tile - nt_hot);
        s_base[tid] = static_cast<uint16_t>(base_ent_hot);
        for (uint32_t k = 0u; k < nt; ++k) {
            out->grp_expert[base_tile_hot + k] = static_cast<int32_t>(tid);
            out->grp_start[base_tile_hot + k] = static_cast<uint16_t>(base_ent_hot + k * static_cast<uint32_t>(TILE_CN));
        }
    } else if (is_cold) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_cold_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_cold_tile[warp - 1]) : 0u;
        const uint32_t base_ent_cold = w_base_ent + (inc_cold_ent - c_cold);
        const uint32_t base_tile_cold = w_base_tile + (inc_cold_tile - nt_cold);
        const uint32_t ent_pos = tot_hot_ent + base_ent_cold;
        s_base[tid] = static_cast<uint16_t>(ent_pos);
        out->grp_expert[tot_hot_tiles + base_tile_cold] = static_cast<int32_t>(tid);
        out->grp_start[tot_hot_tiles + base_tile_cold] = static_cast<uint16_t>(ent_pos);
    }

    if (tid == 511) {
        const uint32_t tot_tiles = tot_hot_tiles + static_cast<uint32_t>(s_w_cold_tile[15]);
        out->grp_start[tot_tiles] = static_cast<uint16_t>(count);
        out->n_groups = static_cast<int32_t>(tot_tiles);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t pos = static_cast<uint32_t>(s_base[my_e]) + my_off;
        out->ent_slot[pos] = static_cast<uint16_t>(tid);
        out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}
#endif

bool fmt_ok(int t) noexcept {
    switch (t) {
        case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            return true;
        default:
            return false;
    }
}

int fmt_qk(int t) noexcept {
    return t == 8 ? 32 : 256;
}

size_t fmt_row_bytes(int t, int n_in) noexcept {
    switch (t) {
        case 8:  return static_cast<size_t>(n_in / 32)  * sizeof(block_q8_0);
        case 10: return static_cast<size_t>(n_in / 256) * sizeof(block_q2_K);
        case 11: return static_cast<size_t>(n_in / 256) * sizeof(block_q3_K);
        case 12: return static_cast<size_t>(n_in / 256) * sizeof(block_q4_K);
        case 13: return static_cast<size_t>(n_in / 256) * sizeof(block_q5_K);
        case 14: return static_cast<size_t>(n_in / 256) * sizeof(block_q6_K);
        case 16: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xxs);
        case 17: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xs);
        case 18: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_xxs);
        case 19: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_s);
        case 21: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_s);
        case 22: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_s);
        case 23: return static_cast<size_t>(n_in / 256) * sizeof(block_iq4_xs);
        case 29: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_m);
        default: return 0;
    }
}

constexpr bool is_moe_kquant_or_q8(int t) noexcept {
    return t == 8 || t == 12 || t == 13 || t == 14;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Cached per-device SM tier for NT=512 dispatch: 1 = other, 2 = SM89 (mp >= 64), 3 = SM120 (mp >= 64).
int sm_nt512_tier() noexcept {
    static int per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 1;
    if (per_dev[dev] == 0) {
        int major = 0, minor = 0, mp = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            if (mp >= 64 && major == 8 && minor == 9) per_dev[dev] = 2;
            else if (mp >= 64 && major == 12 && minor == 0) per_dev[dev] = 3;
            else per_dev[dev] = 1;
        } else {
            (void) cudaGetLastError();
            per_dev[dev] = 1;
        }
    }
    return per_dev[dev];
}

constexpr bool is_sm89_nt256_fmt(int t) noexcept {
    // Q3 / IQ3 / IQ4_XS + Q2_K/Q4_K/Q5_K formats where NT=256 beats NT=512 on SM89 (Q6_K and Q8_0 prefer NT=512).
    return t == 10 || t == 11 || t == 12 || t == 13 || t == 18 || t == 21 || t == 23;
}
#endif

bool use_nt512_now(int n_embd, int n_ff) noexcept {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) n_embd; (void) n_ff;
    return false;
#else
    const int ov = g_nt512_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    if (n_embd != 2048 || n_ff != 512) return false;
    return sm_nt512_tier() >= 2;
#endif
}

template <int NT, int MAX_CN = kLdsNt>
void launch_gu(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
               const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
               size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
               const float* gate_scale, const float* up_scale,
               float limit, int rr, int n_used, int n_embd, int n_ff) {
    switch (gu_type) {
        case 8:
            launch_gu_ty<8, NT, MAX_CN>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale,
                                        limit, rr, n_used, n_embd, n_ff);
            return;
        case 10:
            launch_gu_ty<10, NT, MAX_CN>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale,
                                         limit, rr, n_used, n_embd, n_ff);
            return;
        case 11:
            launch_gu_ty<11, NT, MAX_CN>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale,
                                         limit, rr, n_used, n_embd, n_ff);
            return;
        case 12:
        case 13:
        case 14:
            (void) launch_gu_kquant(gu_type, NT, MAX_CN, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                    gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return;
        case 16:
        case 17:
        case 22:
        case 23:
            (void) launch_gu_iq2(gu_type, NT, MAX_CN, /*q3_opt=*/false, grid, sh, s, table, ids, grp, up_off, gu_row,
                                 xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return;
        case 18:
        case 19:
        case 21:
        case 29:
            (void) launch_gu_iq13(gu_type, NT, MAX_CN, /*q3_opt=*/false, grid, sh, s, table, ids, grp, up_off, gu_row,
                                  xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return;
        default:
            return;
    }
}

#if defined(__HIPCC__)
void launch_gu_kstage(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                      const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                      size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                      const float* gate_scale, const float* up_scale,
                      float limit, int rr, int n_used, int n_embd, int n_ff) {
    if (gu_type == 8) {
        launch_gu_ty<8, 256, kLdsNt, false, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                                  gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        return;
    }
    if (gu_type == 12 || gu_type == 13 || gu_type == 14) {
        (void) launch_gu_kquant_kstage(gu_type, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                       gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
    }
}
#endif

template <int NT, int MAX_CN = kLdsNt>
void launch_down(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                 const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                 size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                 int rr, int n_ff, int n_embd) {
    switch (d_type) {
        case 8:
            launch_down_ty<8, NT, MAX_CN>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            return;
        case 10:
            launch_down_ty<10, NT, MAX_CN>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            return;
        case 11:
            launch_down_ty<11, NT, MAX_CN>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
            return;
        case 12:
        case 13:
        case 14:
            (void) launch_down_kquant(d_type, NT, MAX_CN, grid, sh, s, table, ids, grp, down_off, d_row, hq, out,
                                      rr, n_ff, n_embd);
            return;
        case 16:
        case 17:
        case 22:
        case 23:
            (void) launch_down_iq2(d_type, NT, MAX_CN, /*q3_opt=*/false, grid, sh, s, table, ids, grp, down_off, d_row,
                                   hq, out, rr, n_ff, n_embd);
            return;
        case 18:
        case 19:
        case 21:
        case 29:
            (void) launch_down_iq13(d_type, NT, MAX_CN, /*q3_opt=*/false, grid, sh, s, table, ids, grp, down_off, d_row,
                                    hq, out, rr, n_ff, n_embd);
            return;
        default:
            return;
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Q3_OPT dispatchers: instantiate extra specializations ONLY for {11, 18, 21, 23}.
template <int NT, int MAX_CN>
void launch_gu_q3(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                  const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                  size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                  const float* gate_scale, const float* up_scale,
                  float limit, int rr, int n_used, int n_embd, int n_ff) {
    if (gu_type == 11) {
        launch_gu_ty<11, NT, MAX_CN, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                           gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        return;
    }
    if (gu_type == 23) {
        (void) launch_gu_iq2(gu_type, NT, MAX_CN, /*q3_opt=*/true, grid, sh, s, table, ids, grp, up_off, gu_row,
                             xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        return;
    }
    if (gu_type == 18 || gu_type == 21) {
        (void) launch_gu_iq13(gu_type, NT, MAX_CN, /*q3_opt=*/true, grid, sh, s, table, ids, grp, up_off, gu_row,
                              xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        return;
    }
    launch_gu<NT, MAX_CN>(gu_type, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                          gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
}

template <int NT, int MAX_CN>
void launch_down_q3(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                    const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                    size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                    int rr, int n_ff, int n_embd) {
    if (d_type == 11) {
        launch_down_ty<11, NT, MAX_CN, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        return;
    }
    if (d_type == 23) {
        (void) launch_down_iq2(d_type, NT, MAX_CN, /*q3_opt=*/true, grid, sh, s, table, ids, grp, down_off, d_row,
                               hq, out, rr, n_ff, n_embd);
        return;
    }
    if (d_type == 18 || d_type == 21) {
        (void) launch_down_iq13(d_type, NT, MAX_CN, /*q3_opt=*/true, grid, sh, s, table, ids, grp, down_off, d_row,
                                hq, out, rr, n_ff, n_embd);
        return;
    }
    launch_down<NT, MAX_CN>(d_type, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
}
#endif
}  // namespace

bool poly_moe_fused_enabled() noexcept {
    static const bool on =
        strata::poly::env::env_flag_default("STRATA_POLY_MOE_FUSED", true, strata::poly::env::BoolParse::NonZeroFirst);
    return on;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
static const char* cuda_moe_tiled_env_raw() noexcept {
    static const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_TILED");
    return v;
}
#endif

bool poly_moe_fused_tiled_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = g_tiled_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_cuda_moe_tiled_env(cuda_moe_tiled_env_raw());
    if (env >= 0) return env != 0;
    return STRATA_CUDA_TIER_BOOL("cuda_moe_tiled");
#else
    return false;
#endif
}

bool poly_moe_fused_kquant_nt512_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = g_kquant_nt512_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_cuda_moe_kquant_nt512_env(cuda_moe_tiled_env_raw());
    if (env >= 0) return env != 0;
    return STRATA_CUDA_TIER_BOOL("cuda_moe_kquant_nt512");
#else
    return false;
#endif
}

bool poly_moe_fused_q3_opt_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int ov = g_q3_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on =
        strata::poly::env::env_flag_default("STRATA_POLY_CUDA_MOE_Q3_OPT", false, strata::poly::env::BoolParse::ExactOne);
    return on;
#else
    return false;
#endif
}

bool poly_moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    if (!fmt_ok(gu_type) || !fmt_ok(d_type)) return false;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // All HIP grouped MoE planar-LDS / KSTAGE / NT=512 kernels assume Wave32 (lane = tid & 31, warp = tid >> 5).
    constexpr int kMaxHipDevs = 64;
    static std::atomic<int> hip_wave32[kMaxHipDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxHipDevs) {
        (void) cudaGetLastError();
        return false;
    }
    int w32 = hip_wave32[dev].load(std::memory_order_relaxed);
    if (w32 == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            w32 = (p.warpSize == 32) ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            w32 = -1;
        }
        hip_wave32[dev].store(w32, std::memory_order_relaxed);
    }
    if (w32 <= 0) return false;
    // In HIP auto-mode (STRATA_POLY_MOE_FUSED unset), restrict to K-quant/Q8 types verified clean on ROCm
    // (explicit STRATA_POLY_MOE_FUSED=1 still allows all formats).
    static const bool explicit_on =
        strata::poly::env::env_flag_default("STRATA_POLY_MOE_FUSED", false, strata::poly::env::BoolParse::OneFirst);
    auto hip_auto_ok = [](int t) { return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14; };
    if (!explicit_on && (!hip_auto_ok(gu_type) || !hip_auto_ok(d_type))) return false;
#endif
    if (n_embd <= 0 || n_embd > 4096 || (n_embd % 32) != 0 || (n_embd % fmt_qk(gu_type)) != 0) return false;
    if (n_ff <= 0 || n_ff > 4096 || (n_ff % 32) != 0 || (n_ff % fmt_qk(d_type)) != 0) return false;
    return true;
}

void poly_moe_fused_set_nt512(int mode) noexcept {
    g_nt512_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_force_group(int mode) noexcept {
    g_force_group_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_tiled(int mode) noexcept {
    g_tiled_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_q3_opt(int mode) noexcept {
    g_q3_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void poly_moe_fused_set_kquant_nt512(int mode) noexcept {
    g_kquant_nt512_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_group_run(const int32_t* ids, int rr, int n_used, void* grp_buf, void* stream) {
    if (!ids || !grp_buf || rr < 1 || rr > kMaxGroupSlots || n_used < 1) return;
    const cudaStream_t s = cs(stream);
    PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(grp_buf);
    if (rr <= 64) {
        launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 128) {
        launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 256) {
        launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, ids, rr, n_used, gbuf);
    } else {
        launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, ids, rr, n_used, gbuf);
    }
    check_launch("poly_moe_group_kernel");
}

bool poly_moe_fused_run(int gu_type, int d_type, const PolyMoeFusedArgs& a, void* stream) {
    if (!poly_moe_fused_supported(gu_type, d_type, a.n_embd, a.n_ff)) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out || a.n_tok < 1 || a.n_used < 1) return false;
    const int rr = a.n_tok * a.n_used;
    if (rr < 1 || rr > 65535) return false;

    const cudaStream_t s = cs(stream);
    const int fg = g_force_group_override.load(std::memory_order_relaxed);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fg != 0 && !a.grp_ready && a.grp_buf != nullptr && a.grp_bytes >= kPolyMoeGroupBytes &&
        a.n_tok > 32 && rr <= kMaxGroupSlots && poly_moe_hybrid_tc_enabled()) {
        if (detail::poly_moe_hybrid_tc_run(gu_type, d_type, a, stream)) return true;
    }
#endif
    const bool use_grp = (a.grp_buf != nullptr && a.grp_bytes >= sizeof(PolyMoeGroups) && rr <= kMaxGroupSlots) &&
                         (fg == 1 || (fg < 0 && a.n_tok > 1));
    const bool tiled = use_grp && poly_moe_fused_tiled_enabled();
    const bool use_tile8 = tiled && a.n_tok > 16 &&
                           (static_cast<size_t>(std::max(a.n_embd, a.n_ff) / 32) * 8u * sizeof(block_q8_1) <= 32768u);
    const PolyMoeGroups* grp = nullptr;
    if (use_grp) {
        PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(a.grp_buf);
        if (!a.grp_ready) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (tiled) {
                if (use_tile8) {
                    launch_pdl(poly_moe_group_par_tiled_kernel<8>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                    check_launch("poly_moe_group_par_tiled_kernel<8>");
                } else {
                    launch_pdl(poly_moe_group_par_tiled_kernel<4>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                    check_launch("poly_moe_group_par_tiled_kernel<4>");
                }
            } else
#endif
            {
                if (rr <= 64) {
                    launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, a.ids, rr, a.n_used, gbuf);
                } else if (rr <= 128) {
                    launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, a.ids, rr, a.n_used, gbuf);
                } else if (rr <= 256) {
                    launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, a.ids, rr, a.n_used, gbuf);
                } else {
                    launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
                }
                check_launch("poly_moe_group_kernel");
            }
        }
        grp = gbuf;
    }

    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) tiled;
    (void) use_tile8;
    // On RDNA3/3.5 HIP, runtime cn loops avoid 8-way switch VGPR bloat so MAX_CN=4 (C=3..4) and MAX_CN=8 (C>=5)
    // read shared expert weights ONCE across concurrent users (up to 4x DRAM savings in multi-user AR / DFlash2).
    const int chunk_nt = !use_grp ? 1 : (a.n_tok <= 2 ? 2 : (a.n_tok <= 4 ? 4 : kLdsNt));
    // Q4_K/Q5_K KSTAGE at MAX_CN=8 uses 12.0 KiB 6-plane bank-conflict-free LDS (+ 2 KiB res = 14 KiB -> 8 CTAs/WGP).
    // Q8_0/Q6_K KSTAGE at MAX_CN=8 uses 9.0 KiB K-staged Q8_1 LDS (+ 2 KiB res = 11 KiB -> 8 CTAs/WGP).
    const bool kstage_q45 = (chunk_nt == kLdsNt) && (gu_type == 12 || gu_type == 13) &&
                            (a.n_embd >= 1024) && ((a.n_embd % 1024) == 0);
    const bool kstage_q68 = (chunk_nt == kLdsNt) && (gu_type == 8 || gu_type == 14) &&
                            (a.n_embd >= 2048) && ((a.n_embd % 2048) == 0);
    const bool kstage_gu = kstage_q45 || kstage_q68;
    const bool use_6p_gu = !kstage_gu && (gu_type == 12 || gu_type == 13) &&
                           ((a.n_embd & 511) == 0) && (chunk_nt * (a.n_embd >> 9) <= 16);
    const size_t sh_gu = kstage_q45
        ? static_cast<size_t>(16u * 192u * sizeof(uint32_t))
        : kstage_q68
            ? static_cast<size_t>(4) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1)
            : use_6p_gu
                ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd >> 9) * 192u * sizeof(uint32_t)
                : static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const bool use_6p_dn = (d_type == 12 || d_type == 13) && ((a.n_ff & 511) == 0) &&
                           (chunk_nt * (a.n_ff >> 9) <= 16);
    const bool use_3p_dn = (d_type == 14) && ((a.n_ff & 255) == 0) &&
                           (chunk_nt * (a.n_ff >> 8) <= 16);
    const size_t sh_dn = use_6p_dn
        ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff >> 9) * 192u * sizeof(uint32_t)
        : use_3p_dn
            ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff >> 8) * 96u * sizeof(uint32_t)
            : static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
#else
    const int chunk_nt = !use_grp ? 1 : (use_tile8 ? 8 : (a.n_tok <= 4 ? 4 : kLdsNt));
    const size_t sh_gu = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const size_t sh_dn = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
#endif
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(rr));
    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + kLdsRb - 1) / kLdsRb), static_cast<unsigned>(rr));

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    static_assert(kLdsNt == 4, "CUDA kLdsNt expected 4");
    if (poly_moe_fused_q3_opt_enabled()) {
        const int nt512_ov = g_nt512_override.load(std::memory_order_relaxed);
        const int tier = (nt512_ov < 0 && a.n_embd == 2048 && a.n_ff == 512) ? sm_nt512_tier() : 1;
        const bool kq_shape_ok =
            (nt512_ov < 0) && (a.n_embd == 2048 && a.n_ff == 512) && poly_moe_fused_kquant_nt512_enabled();
        auto want_nt512 = [&](int ty, bool is_gu) -> bool {
            if (nt512_ov >= 0) return nt512_ov == 1;
            if (tier == 3) return true;  // SM120 keeps NT=512 across all n_tok >= 1
            if (tier == 2) {
                // SM89: keep NT=512 for Q6_K/Q8_0/IQ1/IQ2 at all n (including M=1), and for untiled n >= 12 on
                // Q4_K/IQ3_XXS/IQ3_S (e.g. DFlash2 verify); use NT=256 otherwise for Q3/K-quant formats.
                if (!is_sm89_nt256_fmt(ty)) return true;
                if (!tiled && a.n_tok >= 12 && (ty == 12 || ty == 18 || ty == 21)) return true;
                return false;
            }
            if (kq_shape_ok && is_moe_kquant_or_q8(ty)) return is_gu ? (a.n_tok < 48 || use_tile8) : (a.n_tok < 48);
            return false;
        };
        const bool nt512_gu = want_nt512(gu_type, true);
        const bool nt512_dn = want_nt512(d_type, false);
        if (use_tile8) {
            if (nt512_gu) {
                launch_gu_q3<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                     static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<512,8,q3>");
            } else {
                launch_gu_q3<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                     static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                     a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<256,8,q3>");
            }
            if (nt512_dn && a.n_tok < 48) {
                launch_down_q3<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                       static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<512,8,q3>");
            } else {
                launch_down_q3<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                       static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<256,8,q3>");
            }
            return true;
        }
        if (nt512_gu) {
            launch_gu_q3<512, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                      static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                      a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,q3>");
        } else if (chunk_nt == 1) {
            launch_gu_q3<256, 1>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                 static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                 a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,1,q3>");
        } else {
            launch_gu_q3<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                      static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                      a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,4,q3>");
        }
        if (nt512_dn) {
            launch_down_q3<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                        static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,q3>");
        } else if (chunk_nt == 1) {
            launch_down_q3<256, 1>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                   static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,1,q3>");
        } else {
            launch_down_q3<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                        static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,4,q3>");
        }
        return true;
    }
#endif

    const int nt512_ov = g_nt512_override.load(std::memory_order_relaxed);
    const bool base_nt512 = use_nt512_now(a.n_embd, a.n_ff);
    const bool kq_shape_ok =
        (nt512_ov < 0) && (a.n_embd == 2048 && a.n_ff == 512) && poly_moe_fused_kquant_nt512_enabled();
    const bool gu_nt512 = base_nt512 || (kq_shape_ok && is_moe_kquant_or_q8(gu_type) && (a.n_tok < 48 || use_tile8));
    const bool dn_nt512 = base_nt512 || (kq_shape_ok && is_moe_kquant_or_q8(d_type) && a.n_tok < 48);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (use_tile8) {
        if (gu_nt512) {
            launch_gu<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,8>");
        } else {
            launch_gu<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>");
        }
        if (dn_nt512 && a.n_tok < 48) {
            launch_down<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,8>");
        } else {
            launch_down<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>");
        }
        return true;
    }
#else
    (void) gu_nt512;
    (void) dn_nt512;
#endif
    bool gu_launched = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (gu_nt512) {
        launch_gu<512, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                               static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                               a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<512>");
        gu_launched = true;
    }
#endif
    if (!gu_launched) {
        if (chunk_nt == 1) {
            launch_gu<256, 1>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,1>");
        } else if (chunk_nt == 2) {
            launch_gu<256, 2>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,2>");
        } else if (chunk_nt == 4) {
#if defined(__HIPCC__)
            if (use_6p_gu && (gu_type == 12 || gu_type == 13)) {
                (void) launch_gu_kquant(gu_type, 512, 4, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                        static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                        a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<512,4>");
            } else {
                launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                  static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                  a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<256,4>");
            }
#else
            launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,4>");
#endif
        } else {
#if defined(__HIPCC__)
            if (kstage_gu) {
                launch_gu_kstage(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                 static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                 a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<kstage>");
            } else {
                launch_gu<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                       static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                       a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
                check_launch("poly_gu_fused_kernel<256,8>");
            }
#else
            launch_gu<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                   static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                   a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>");
#endif
        }
    }

    bool dn_launched = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (q6k_down_sm120::maybe_launch(d_type, a.n_tok, a.n_embd, a.n_ff, nt512_ov, a.residency_verified,
                                     a.table, a.ids, grp, a.down_off,
                                     static_cast<const block_q8_1*>(a.hq), a.out, rr, s)) {
        check_launch("q6k_down_sm120_kernel");
        dn_launched = true;
    } else if (q5k_down_sm120::maybe_launch(d_type, a.n_tok, a.n_embd, a.n_ff, nt512_ov, a.residency_verified,
                                            a.table, a.ids, grp, a.down_off,
                                            static_cast<const block_q8_1*>(a.hq), a.out, rr, s)) {
        check_launch("q5k_down_sm120_kernel");
        dn_launched = true;
    } else if (dn_nt512) {
        launch_down<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                 static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512>");
        dn_launched = true;
    }
#elif !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (dn_nt512) {
        launch_down<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                 static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512>");
        dn_launched = true;
    }
#endif
    if (!dn_launched) {
        if (chunk_nt == 1) {
            launch_down<256, 1>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,1>");
        } else if (chunk_nt == 2) {
            launch_down<256, 2>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,2>");
        } else if (chunk_nt == 4) {
#if defined(__HIPCC__)
            if ((use_6p_dn || use_3p_dn) && (d_type == 12 || d_type == 13 || d_type == 14)) {
                (void) launch_down_kquant(d_type, 512, 4, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                          static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<512,4>");
            } else {
                launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                    static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<256,4>");
            }
#else
            launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,4>");
#endif
        } else {
#if defined(__HIPCC__)
            if ((use_6p_dn || use_3p_dn) && (d_type == 12 || d_type == 13 || d_type == 14)) {
                (void) launch_down_kquant(d_type, 512, kLdsNt, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                          static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<512,8>");
            } else {
                launch_down<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                         static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
                check_launch("poly_down_lds_kernel<256,8>");
            }
#else
            launch_down<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                     static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>");
#endif
        }
    }
    return true;
}

namespace detail {

bool poly_moe_fused_run_cold(int gu_type, int d_type, const PolyMoeFusedArgs& a, int max_cn, int grid_y_cap,
                             void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (!poly_moe_fused_supported(gu_type, d_type, a.n_embd, a.n_ff)) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out || !a.grp_buf || a.n_tok < 1 || a.n_used < 1 || grid_y_cap < 1) {
        return false;
    }
    const int rr = a.n_tok * a.n_used;
    const cudaStream_t s = cs(stream);
    const PolyMoeGroups* grp = static_cast<const PolyMoeGroups*>(a.grp_buf);
    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;

    const bool use_tile8 = (max_cn >= 8) &&
                           (static_cast<size_t>(std::max(a.n_embd, a.n_ff) / 32) * 8u * sizeof(block_q8_1) <= 32768u);
    const int chunk_nt = use_tile8 ? 8 : 4;
    const size_t sh_gu = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const size_t sh_dn = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(grid_y_cap));
    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + kLdsRb - 1) / kLdsRb), static_cast<unsigned>(grid_y_cap));
    const bool nt512 = use_nt512_now(a.n_embd, a.n_ff);

    if (use_tile8) {
        if (nt512) {
            launch_gu<512, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<512,8>(cold)");
        } else {
            launch_gu<256, 8>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>(cold)");
        }
        if (nt512 && a.n_tok < 48) {
            launch_down<512, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<512,8>(cold)");
        } else {
            launch_down<256, 8>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>(cold)");
        }
    } else if (nt512) {
        launch_gu<512, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<512,4>(cold)");
        launch_down<512, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512,4>(cold)");
    } else {
        launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,4>(cold)");
        launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,4>(cold)");
    }
    return true;
#else
    (void) gu_type; (void) d_type; (void) a; (void) max_cn; (void) grid_y_cap; (void) stream;
    return false;
#endif
}

}  // namespace detail

}  // namespace strata::poly
