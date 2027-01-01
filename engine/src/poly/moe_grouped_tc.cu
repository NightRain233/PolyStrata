// src/poly/moe_grouped_tc.cu - Opt-in CUDA SM80+ hybrid grouped MoE fast path (STRATA_POLY_CUDA_MOE_HYBRID_TC=1).
//
// Splits routed experts in one parallel SMEM-histogram pass (n_tok > 32, rr <= 512) into:
//   - Hot experts (cnt >= 8), tiled into TILE_CN=32 -> SM80+ mma.sync.m16n8k32 INT8 Tensor Core kernels
//     (fused gate+up+SwiGLU+clamp+Q8_1, followed by TC down) on the caller's stream.
//   - Cold experts (0 < cnt < 8) -> existing SIMT poly_gu_fused + poly_down_lds kernels running concurrently
//     on a per-(device, stream) non-blocking side stream (forked/joined via CUDA events, capturing cleanly into
//     one CUDA Graph) using disjoint cold group & Q8_1 scratch buffers.
//
// Supports Q4_K (12), Q5_K (13), Q6_K (14), and Q8_0 (8) for both GU and Down.  Default OFF; always inactive on
// HIP, Metal, SYCL, and CUDA < sm_80.
#define STRATA_Q81_FASTMATH_DIV 1
#include "moe_grouped.hpp"

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_POLY_NO_SM80_CUDA)

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kMaxDevs = 16;
constexpr size_t kMaxStreamStates = 64;

struct TcQ81Block {
    half2 ds;
    int8_t qs[32];
};
struct TcQ80Block {
    half d;
    int8_t qs[32];
};
struct TcQ4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct TcQ5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct TcQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(TcQ81Block) == 36);
static_assert(sizeof(TcQ80Block) == 34);
static_assert(sizeof(TcQ4KBlock) == 144);
static_assert(sizeof(TcQ5KBlock) == 176);
static_assert(sizeof(TcQ6KBlock) == 210);

std::atomic<int> g_hybrid_tc_override{-1};
std::atomic<int> g_dev_supported[kMaxDevs];  // 0 = unknown, 1 = unsupported, 2 = supported

struct MoeHybridTcSnapshot {
    cudaStream_t s_cold = nullptr;
    cudaEvent_t ev_grp = nullptr;
    cudaEvent_t ev_join = nullptr;
    void* d_grp_cold = nullptr;
    void* d_hq_cold = nullptr;
};

struct MoeHybridTcState {
    bool ready = false;
    cudaStream_t key_stream = nullptr;
    size_t hq_cap_bytes = 0;
    cudaStream_t s_cold = nullptr;
    cudaEvent_t ev_grp = nullptr;
    cudaEvent_t ev_join = nullptr;
    void* d_grp_cold = nullptr;
    void* d_hq_cold = nullptr;
    // Retired d_hq_cold buffers kept alive until stream release so captured graphs never dangle.
    std::vector<void*> retired_hq;
};

struct MoeHybridTcDeviceTable {
    std::vector<MoeHybridTcState> slots;
};

MoeHybridTcDeviceTable g_dev_tables[kMaxDevs];
std::mutex g_state_mu;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

bool try_get_state(int dev, cudaStream_t key_stream, size_t hq_need_bytes, MoeHybridTcSnapshot& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_state_mu);
    const MoeHybridTcDeviceTable& tbl = g_dev_tables[dev];
    for (const MoeHybridTcState& st : tbl.slots) {
        if (st.key_stream == key_stream) {
            if (st.ready && st.hq_cap_bytes >= hq_need_bytes) {
                out.s_cold = st.s_cold;
                out.ev_grp = st.ev_grp;
                out.ev_join = st.ev_join;
                out.d_grp_cold = st.d_grp_cold;
                out.d_hq_cold = st.d_hq_cold;
                return true;
            }
            return false;
        }
    }
    return false;
}

bool ensure_state(int dev, cudaStream_t key_stream, size_t hq_need_bytes,
                  MoeHybridTcSnapshot* out = nullptr) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_state_mu);
    MoeHybridTcDeviceTable& tbl = g_dev_tables[dev];

    for (MoeHybridTcState& st : tbl.slots) {
        if (st.key_stream != key_stream) continue;
        if (st.ready && st.hq_cap_bytes >= hq_need_bytes) {
            if (out) {
                out->s_cold = st.s_cold;
                out->ev_grp = st.ev_grp;
                out->ev_join = st.ev_join;
                out->d_grp_cold = st.d_grp_cold;
                out->d_hq_cold = st.d_hq_cold;
            }
            return true;
        }
        void* new_hq = nullptr;
        if (cudaMalloc(&new_hq, hq_need_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (st.d_hq_cold != nullptr) {
            try {
                st.retired_hq.push_back(st.d_hq_cold);
            } catch (...) {
                (void) cudaFree(new_hq);
                return false;
            }
        }
        st.d_hq_cold = new_hq;
        st.hq_cap_bytes = hq_need_bytes;
        st.ready = true;
        if (out) {
            out->s_cold = st.s_cold;
            out->ev_grp = st.ev_grp;
            out->ev_join = st.ev_join;
            out->d_grp_cold = st.d_grp_cold;
            out->d_hq_cold = st.d_hq_cold;
        }
        return true;
    }

    if (tbl.slots.size() >= kMaxStreamStates) return false;

    cudaStream_t s_cold = nullptr;
    cudaEvent_t ev_grp = nullptr;
    cudaEvent_t ev_join = nullptr;
    void* d_grp_cold = nullptr;
    void* d_hq_cold = nullptr;
    auto cleanup = [&]() noexcept {
        if (d_hq_cold) (void) cudaFree(d_hq_cold);
        if (d_grp_cold) (void) cudaFree(d_grp_cold);
        if (ev_join) (void) cudaEventDestroy(ev_join);
        if (ev_grp) (void) cudaEventDestroy(ev_grp);
        if (s_cold) (void) cudaStreamDestroy(s_cold);
        (void) cudaGetLastError();
    };

    if (cudaStreamCreateWithFlags(&s_cold, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_grp, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&d_grp_cold, kPolyMoeGroupBytes) != cudaSuccess ||
        cudaMalloc(&d_hq_cold, hq_need_bytes) != cudaSuccess) {
        cleanup();
        return false;
    }

    MoeHybridTcState st{};
    st.ready = true;
    st.key_stream = key_stream;
    st.hq_cap_bytes = hq_need_bytes;
    st.s_cold = s_cold;
    st.ev_grp = ev_grp;
    st.ev_join = ev_join;
    st.d_grp_cold = d_grp_cold;
    st.d_hq_cold = d_hq_cold;
    try {
        tbl.slots.push_back(std::move(st));
    } catch (...) {
        cleanup();
        return false;
    }
    if (out) {
        out->s_cold = s_cold;
        out->ev_grp = ev_grp;
        out->ev_join = ev_join;
        out->d_grp_cold = d_grp_cold;
        out->d_hq_cold = d_hq_cold;
    }
    return true;
}

bool tc_fmt_ok(int t) noexcept {
    return t == 8 || t == 12 || t == 13 || t == 14;
}

int tc_fmt_qk(int t) noexcept {
    return (t == 8) ? 32 : 256;
}

size_t tc_row_bytes(int t, int n_in) noexcept {
    switch (t) {
        case 8:  return static_cast<size_t>(n_in / 32)  * sizeof(TcQ80Block);
        case 12: return static_cast<size_t>(n_in / 256) * sizeof(TcQ4KBlock);
        case 13: return static_cast<size_t>(n_in / 256) * sizeof(TcQ5KBlock);
        case 14: return static_cast<size_t>(n_in / 256) * sizeof(TcQ6KBlock);
        default: return 0;
    }
}

// ---- Device helpers ----

// Exact int32 -> FP32 conversion for |x| <= 4,194,303 (< 2^22).
// Every caller passes single-block dot products (|d| <= 32*128*127 = 520,192), sums (|d2| <= 4,064),
// or 6..8-bit scales (|sc| <= 128), NEVER int32 products d * sc.
__device__ __forceinline__ float i2f_fast(int x) {
    return __int_as_float(0x4B400000 + x) - 12582912.0f;
}

template <int WIDTH = 32>
__device__ __forceinline__ uint32_t warp_scan_inc(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int src_size) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

__device__ __forceinline__ void decode_q45_scales(const uint8_t* sc, int j,
                                                  int& sc0, int& sc1, int& m0, int& m1) {
    const int i0 = 2 * j;
    const int i1 = i0 + 1;
    auto one = [&](int idx, int& s, int& m) {
        if (idx < 4) {
            s = sc[idx] & 63;
            m = sc[idx + 4] & 63;
        } else {
            s = (sc[idx + 4] & 0x0F) | ((sc[idx - 4] >> 6) << 4);
            m = (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4);
        }
    };
    one(i0, sc0, m0);
    one(i1, sc1, m1);
}

__device__ __forceinline__ int smem_load_int_b2(const void* p, int i32) {
    const uint16_t* u16 = static_cast<const uint16_t*>(p) + 2 * i32;
    return static_cast<int>(static_cast<uint32_t>(u16[0]) | (static_cast<uint32_t>(u16[1]) << 16));
}

// ---- Kernel 0: Parallel SMEM-histogram Hot/Cold Split Grouper ----
// Splits count <= 512 routed slots into two disjoint PolyMoeGroups structs in one launch:
//   hot_out  : experts with cnt >= HOT_MIN, tiled into ceil(cnt / TILE_CN) tiles of <= TILE_CN entries
//   cold_out : experts with 0 < cnt < HOT_MIN (1 group per expert)
// Handles expert IDs in [0, 512) in parallel O(1) scan; falls back cleanly in-kernel for any ID outside [0, 512).
template <int HOT_MIN, int TILE_CN>
__global__ void __launch_bounds__(512)
poly_moe_split_group_kernel(const int32_t* ids_, int count, int n_used,
                            PolyMoeGroups* hot_out_, PolyMoeGroups* cold_out_) {
    static_assert(HOT_MIN * 2 <= TILE_CN, "HOT_MIN*2 <= TILE_CN guarantees hot n_groups <= count / HOT_MIN");
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ hot_out = hot_out_;
    PolyMoeGroups* __restrict__ cold_out = cold_out_;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint16_t s_base[512];
    __shared__ uint16_t s_w_hot_ent[16];
    __shared__ uint16_t s_w_hot_tile[16];
    __shared__ uint16_t s_w_cold_ent[16];
    __shared__ uint16_t s_w_cold_tile[16];
    __shared__ uint32_t s_oob;
    // OOB (>=512 or <0 expert ID) fallback scratch.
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
            uint32_t h_tile = 0u, h_acc = 0u;
            uint32_t c_tile = 0u, c_acc = 0u;
            for (int g = 0; g < ng; ++g) {
                const uint32_t cg = s_cnt[g];
                if (cg >= static_cast<uint32_t>(HOT_MIN)) {
                    s_base[g] = static_cast<uint16_t>(h_acc);
                    const uint32_t nt = (cg + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
                    for (uint32_t k = 0u; k < nt; ++k) {
                        hot_out->grp_expert[h_tile] = s_lead_expert[g];
                        hot_out->grp_start[h_tile] = static_cast<uint16_t>(h_acc + k * static_cast<uint32_t>(TILE_CN));
                        ++h_tile;
                    }
                    h_acc += cg;
                } else if (cg > 0u) {
                    s_base[g] = static_cast<uint16_t>(c_acc);
                    cold_out->grp_expert[c_tile] = s_lead_expert[g];
                    cold_out->grp_start[c_tile] = static_cast<uint16_t>(c_acc);
                    ++c_tile;
                    c_acc += cg;
                }
            }
            hot_out->grp_start[h_tile] = static_cast<uint16_t>(h_acc);
            hot_out->n_groups = static_cast<int32_t>(h_tile);
            cold_out->grp_start[c_tile] = static_cast<uint16_t>(c_acc);
            cold_out->n_groups = static_cast<int32_t>(c_tile);
        }
        __syncthreads();

        if (tid < count) {
            const int g = static_cast<int>(s_grp[lead]);
            const int pos = static_cast<int>(s_base[g]) + prev;
            PolyMoeGroups* dst = (s_cnt[g] >= static_cast<uint32_t>(HOT_MIN)) ? hot_out : cold_out;
            dst->ent_slot[pos] = static_cast<uint16_t>(tid);
            dst->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
        }
        return;
    }

    const uint32_t c = s_cnt[tid];
    const bool is_hot = (c >= static_cast<uint32_t>(HOT_MIN));
    const bool is_cold = (c > 0u && c < static_cast<uint32_t>(HOT_MIN));
    const uint32_t nt_hot = is_hot ? ((c + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN)) : 0u;
    const uint32_t c_hot = is_hot ? c : 0u;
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

    if (is_hot) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_hot_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_hot_tile[warp - 1]) : 0u;
        const uint32_t base_ent = w_base_ent + (inc_hot_ent - c_hot);
        const uint32_t base_tile = w_base_tile + (inc_hot_tile - nt_hot);
        s_base[tid] = static_cast<uint16_t>(base_ent);
        for (uint32_t k = 0u; k < nt_hot; ++k) {
            hot_out->grp_expert[base_tile + k] = static_cast<int32_t>(tid);
            hot_out->grp_start[base_tile + k] = static_cast<uint16_t>(base_ent + k * static_cast<uint32_t>(TILE_CN));
        }
    } else if (is_cold) {
        const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_cold_ent[warp - 1]) : 0u;
        const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_cold_tile[warp - 1]) : 0u;
        const uint32_t base_ent = w_base_ent + (inc_cold_ent - c_cold);
        const uint32_t base_tile = w_base_tile + (inc_cold_tile - nt_cold);
        s_base[tid] = static_cast<uint16_t>(base_ent);
        cold_out->grp_expert[base_tile] = static_cast<int32_t>(tid);
        cold_out->grp_start[base_tile] = static_cast<uint16_t>(base_ent);
    }

    if (tid == 511) {
        const uint32_t tot_ht = static_cast<uint32_t>(s_w_hot_tile[15]);
        const uint32_t tot_he = static_cast<uint32_t>(s_w_hot_ent[15]);
        hot_out->grp_start[tot_ht] = static_cast<uint16_t>(tot_he);
        hot_out->n_groups = static_cast<int32_t>(tot_ht);

        const uint32_t tot_ct = static_cast<uint32_t>(s_w_cold_tile[15]);
        const uint32_t tot_ce = static_cast<uint32_t>(s_w_cold_ent[15]);
        cold_out->grp_start[tot_ct] = static_cast<uint16_t>(tot_ce);
        cold_out->n_groups = static_cast<int32_t>(tot_ct);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t pos = static_cast<uint32_t>(s_base[my_e]) + my_off;
        PolyMoeGroups* dst = (s_cnt[my_e] >= static_cast<uint32_t>(HOT_MIN)) ? hot_out : cold_out;
        dst->ent_slot[pos] = static_cast<uint16_t>(tid);
        dst->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}

// ---- Shared epilogue helper for all GU TC kernels ----

template <int TILE_CN>
__device__ __forceinline__ void gu_reduce_half(const float (&part)[2][4][16][TILE_CN],
                                               float (&swiglu)[TILE_CN][32],
                                               int half, int cn, int tid,
                                               float s_gate, float s_up, float limit) {
    for (int idx = tid; idx < 16 * cn; idx += 128) {
        const int row = idx & 15;
        const int col = idx >> 4;
        const float gv_raw = (part[0][0][row][col] + part[0][1][row][col]) +
                             (part[0][2][row][col] + part[0][3][row][col]);
        const float uv_raw = (part[1][0][row][col] + part[1][1][row][col]) +
                             (part[1][2][row][col] + part[1][3][row][col]);
        const float gg = fminf(gv_raw * s_gate, limit);
        const float uu = fminf(fmaxf(uv_raw * s_up, -limit), limit);
        swiglu[col][half * 16 + row] = (gg / (1.0f + expf(-gg))) * uu;
    }
}

template <int TILE_CN>
__device__ __forceinline__ void gu_quantize_q8_1(const float (&swiglu)[TILE_CN][32],
                                                 TcQ81Block* __restrict__ hq,
                                                 int e0, int cn, int hb, int bx, int wp, int lane) {
    for (int col = wp; col < cn; col += 4) {
        const float xi = swiglu[col][lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
        TcQ81Block& dst = hq[static_cast<size_t>(e0 + col) * hb + bx];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = strata::kernels::q8_1_ds(d, sum);
    }
}

// ---- Kernel 1: Hot GU Q4_K / Q5_K INT8 TC (2-stage cp.async.ca, fused SwiGLU + clamp + Q8_1) ----

template <bool IsQ5K, int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_gu_q45k_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                      size_t up_off, size_t gu_row,
                      const TcQ81Block* xq_, TcQ81Block* hq_,
                      const float* gate_scale_, const float* up_scale_,
                      float limit, int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, TcQ5KBlock, TcQ4KBlock>;
    constexpr int kBlkBytes = static_cast<int>(sizeof(Block));
    constexpr int kChunks = kBlkBytes / 16;      // 9 (Q4_K) or 11 (Q5_K)
    constexpr int kTotalChunks = 16 * kChunks;
    constexpr int NTILES = TILE_CN / 8;

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT xq = xq_;
    TcQ81Block* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    union alignas(16) WorkSmem {
        uint8_t gu[2][2][16][kBlkBytes];
        float part[2][4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ float s_swiglu[TILE_CN][32];
    __shared__ int s_tok[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_tok[tid] = static_cast<int>(grp->ent_tok[e0 + tid]);
    __syncthreads();

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(blob) | up_off) & 15u) == 0u;
    const int nb = n_embd / 256, x_stride = n_embd / 32, hb = n_ff / 32;
    const int r32 = static_cast<int>(blockIdx.x) * 32;
    const int j = wp, bq8_offset = 2 * j, qs_off = 16 * bq8_offset + 4 * t;

    for (int half = 0; half < 2; ++half) {
        const int r0 = r32 + half * 16;
        const uint8_t* g_base = blob + static_cast<size_t>(r0) * gu_row;
        const uint8_t* u_base = blob + up_off + static_cast<size_t>(r0) * gu_row;

        auto stage = [&](int kbx, int st) {
            const size_t boff = static_cast<size_t>(kbx) * kBlkBytes;
            if (aligned16) {
#pragma unroll
                for (int i = tid; i < kTotalChunks; i += 128) {
                    const int r = i / kChunks, c = i - r * kChunks;
                    cp_async16(&s_work.gu[st][0][r][c * 16], g_base + static_cast<size_t>(r) * gu_row + boff + c * 16);
                    cp_async16(&s_work.gu[st][1][r][c * 16], u_base + static_cast<size_t>(r) * gu_row + boff + c * 16);
                }
                cp_commit();
            } else {
                constexpr int kU16 = kBlkBytes / 2;
                for (int i = tid; i < 16 * kU16; i += 128) {
                    const int r = i / kU16, c = i - r * kU16;
                    reinterpret_cast<uint16_t*>(s_work.gu[st][0][r])[c] =
                        reinterpret_cast<const uint16_t*>(g_base + static_cast<size_t>(r) * gu_row + boff)[c];
                    reinterpret_cast<uint16_t*>(s_work.gu[st][1][r])[c] =
                        reinterpret_cast<const uint16_t*>(u_base + static_cast<size_t>(r) * gu_row + boff)[c];
                }
            }
        };
        stage(0, 0);

        float acc_g[NTILES][4], acc_u[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                acc_g[nt][f] = 0.0f;
                acc_u[nt][f] = 0.0f;
            }
        }

#pragma unroll 1
        for (int kbx = 0; kbx < nb; ++kbx) {
            const int cur = kbx & 1, nxt = cur ^ 1;
            if (aligned16) {
                if (kbx + 1 < nb) {
                    stage(kbx + 1, nxt);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
            }
            __syncthreads();

            const Block* ga = reinterpret_cast<const Block*>(s_work.gu[cur][0][r_g]);
            const Block* gb = reinterpret_cast<const Block*>(s_work.gu[cur][0][r_g + 8]);
            const int* qga = reinterpret_cast<const int*>(ga->qs + qs_off);
            const int* qgb = reinterpret_cast<const int*>(gb->qs + qs_off);
            const int vga0 = qga[0], vga1 = qga[4], vgb0 = qgb[0], vgb1 = qgb[4];
            uint32_t g00_a, g10_a, g01_a, g11_a, g00_b, g10_b, g01_b, g11_b;
            if constexpr (IsQ5K) {
                const int* qha = reinterpret_cast<const int*>(ga->qh + 4 * t);
                const int* qhb = reinterpret_cast<const int*>(gb->qh + 4 * t);
                const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
                const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
                g00_a = static_cast<uint32_t>(vga0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0) << 4) & 0x10101010u);
                g10_a = static_cast<uint32_t>(vga1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1) << 4) & 0x10101010u);
                g01_a = static_cast<uint32_t>((vga0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0 >> 1) << 4) & 0x10101010u);
                g11_a = static_cast<uint32_t>((vga1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1 >> 1) << 4) & 0x10101010u);
                g00_b = static_cast<uint32_t>(vgb0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0) << 4) & 0x10101010u);
                g10_b = static_cast<uint32_t>(vgb1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1) << 4) & 0x10101010u);
                g01_b = static_cast<uint32_t>((vgb0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0 >> 1) << 4) & 0x10101010u);
                g11_b = static_cast<uint32_t>((vgb1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1 >> 1) << 4) & 0x10101010u);
            } else {
                g00_a = static_cast<uint32_t>(vga0 & 0x0f0f0f0f);
                g10_a = static_cast<uint32_t>(vga1 & 0x0f0f0f0f);
                g01_a = static_cast<uint32_t>((vga0 >> 4) & 0x0f0f0f0f);
                g11_a = static_cast<uint32_t>((vga1 >> 4) & 0x0f0f0f0f);
                g00_b = static_cast<uint32_t>(vgb0 & 0x0f0f0f0f);
                g10_b = static_cast<uint32_t>(vgb1 & 0x0f0f0f0f);
                g01_b = static_cast<uint32_t>((vgb0 >> 4) & 0x0f0f0f0f);
                g11_b = static_cast<uint32_t>((vgb1 >> 4) & 0x0f0f0f0f);
            }

            int gsc0_a, gsc1_a, gm0_a, gm1_a, gsc0_b, gsc1_b, gm0_b, gm1_b;
            decode_q45_scales(ga->scales, j, gsc0_a, gsc1_a, gm0_a, gm1_a);
            decode_q45_scales(gb->scales, j, gsc0_b, gsc1_b, gm0_b, gm1_b);
            const float2 gdm_a = __half22float2(ga->dm), gdm_b = __half22float2(gb->dm);
            const float fg_s0a = gdm_a.x * i2f_fast(gsc0_a), fg_s1a = gdm_a.x * i2f_fast(gsc1_a);
            const float fg_m0a = gdm_a.y * i2f_fast(gm0_a),  fg_m1a = gdm_a.y * i2f_fast(gm1_a);
            const float fg_s0b = gdm_b.x * i2f_fast(gsc0_b), fg_s1b = gdm_b.x * i2f_fast(gsc1_b);
            const float fg_m0b = gdm_b.y * i2f_fast(gm0_b),  fg_m1b = gdm_b.y * i2f_fast(gm1_b);

            const Block* ua = reinterpret_cast<const Block*>(s_work.gu[cur][1][r_g]);
            const Block* ub = reinterpret_cast<const Block*>(s_work.gu[cur][1][r_g + 8]);
            const int* qua = reinterpret_cast<const int*>(ua->qs + qs_off);
            const int* qub = reinterpret_cast<const int*>(ub->qs + qs_off);
            const int vua0 = qua[0], vua1 = qua[4], vub0 = qub[0], vub1 = qub[4];
            uint32_t u00_a, u10_a, u01_a, u11_a, u00_b, u10_b, u01_b, u11_b;
            if constexpr (IsQ5K) {
                const int* qha = reinterpret_cast<const int*>(ua->qh + 4 * t);
                const int* qhb = reinterpret_cast<const int*>(ub->qh + 4 * t);
                const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
                const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
                u00_a = static_cast<uint32_t>(vua0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0) << 4) & 0x10101010u);
                u10_a = static_cast<uint32_t>(vua1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1) << 4) & 0x10101010u);
                u01_a = static_cast<uint32_t>((vua0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0 >> 1) << 4) & 0x10101010u);
                u11_a = static_cast<uint32_t>((vua1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1 >> 1) << 4) & 0x10101010u);
                u00_b = static_cast<uint32_t>(vub0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0) << 4) & 0x10101010u);
                u10_b = static_cast<uint32_t>(vub1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1) << 4) & 0x10101010u);
                u01_b = static_cast<uint32_t>((vub0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0 >> 1) << 4) & 0x10101010u);
                u11_b = static_cast<uint32_t>((vub1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1 >> 1) << 4) & 0x10101010u);
            } else {
                u00_a = static_cast<uint32_t>(vua0 & 0x0f0f0f0f);
                u10_a = static_cast<uint32_t>(vua1 & 0x0f0f0f0f);
                u01_a = static_cast<uint32_t>((vua0 >> 4) & 0x0f0f0f0f);
                u11_a = static_cast<uint32_t>((vua1 >> 4) & 0x0f0f0f0f);
                u00_b = static_cast<uint32_t>(vub0 & 0x0f0f0f0f);
                u10_b = static_cast<uint32_t>(vub1 & 0x0f0f0f0f);
                u01_b = static_cast<uint32_t>((vub0 >> 4) & 0x0f0f0f0f);
                u11_b = static_cast<uint32_t>((vub1 >> 4) & 0x0f0f0f0f);
            }

            int usc0_a, usc1_a, um0_a, um1_a, usc0_b, usc1_b, um0_b, um1_b;
            decode_q45_scales(ua->scales, j, usc0_a, usc1_a, um0_a, um1_a);
            decode_q45_scales(ub->scales, j, usc0_b, usc1_b, um0_b, um1_b);
            const float2 udm_a = __half22float2(ua->dm), udm_b = __half22float2(ub->dm);
            const float fu_s0a = udm_a.x * i2f_fast(usc0_a), fu_s1a = udm_a.x * i2f_fast(usc1_a);
            const float fu_m0a = udm_a.y * i2f_fast(um0_a),  fu_m1a = udm_a.y * i2f_fast(um1_a);
            const float fu_s0b = udm_b.x * i2f_fast(usc0_b), fu_s1b = udm_b.x * i2f_fast(usc1_b);
            const float fu_m0b = udm_b.y * i2f_fast(um0_b),  fu_m1b = udm_b.y * i2f_fast(um1_b);

            const int x_blk0 = kbx * 8 + bq8_offset;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = nt * 8;
                if (cb >= cn) break;
                const int cg = cb + r_g;
                const TcQ81Block* xg = (cg < cn) ? (xq + static_cast<size_t>(s_tok[cg]) * x_stride + x_blk0) : nullptr;
                const uint32_t b0_0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[0].qs)[t]) : 0u;
                const uint32_t b1_0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[0].qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[1].qs)[t]) : 0u;
                const uint32_t b1_1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[1].qs)[4 + t]) : 0u;

                // Exact sum(qs) via DP4A + 4-lane warp reduction (matches vec_dot_q4_K/q5_K_q8_1 in moe_grouped.cu).
                int d2_0_my = STRATA_DP4A(0x01010101, static_cast<int>(b0_0),
                                          STRATA_DP4A(0x01010101, static_cast<int>(b1_0), 0));
                int d2_1_my = STRATA_DP4A(0x01010101, static_cast<int>(b0_1),
                                          STRATA_DP4A(0x01010101, static_cast<int>(b1_1), 0));
                d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 1);
                d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 2);
                d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 1);
                d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 2);

                const int lc0 = min(2 * t, cn - 1 - cb);
                const int lc1 = min(2 * t + 1, cn - 1 - cb);
                const TcQ81Block* xc0 = xq + static_cast<size_t>(s_tok[cb + lc0]) * x_stride + x_blk0;
                const TcQ81Block* xc1 = xq + static_cast<size_t>(s_tok[cb + lc1]) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);
                const float fd2_0_c0 = d8_0_c0 * i2f_fast(__shfl_sync(0xffffffffu, d2_0_my, 4 * lc0));
                const float fd2_0_c1 = d8_0_c1 * i2f_fast(__shfl_sync(0xffffffffu, d2_0_my, 4 * lc1));
                const float fd2_1_c0 = d8_1_c0 * i2f_fast(__shfl_sync(0xffffffffu, d2_1_my, 4 * lc0));
                const float fd2_1_c1 = d8_1_c1 * i2f_fast(__shfl_sync(0xffffffffu, d2_1_my, 4 * lc1));

                int d0[4], d1[4];
                mma_s8(d0, g00_a, g00_b, g10_a, g10_b, b0_0, b1_0);
                mma_s8(d1, g01_a, g01_b, g11_a, g11_b, b0_1, b1_1);
                acc_g[nt][0] += d8_0_c0 * i2f_fast(d0[0]) * fg_s0a + d8_1_c0 * i2f_fast(d1[0]) * fg_s1a
                              - fd2_0_c0 * fg_m0a - fd2_1_c0 * fg_m1a;
                acc_g[nt][1] += d8_0_c1 * i2f_fast(d0[1]) * fg_s0a + d8_1_c1 * i2f_fast(d1[1]) * fg_s1a
                              - fd2_0_c1 * fg_m0a - fd2_1_c1 * fg_m1a;
                acc_g[nt][2] += d8_0_c0 * i2f_fast(d0[2]) * fg_s0b + d8_1_c0 * i2f_fast(d1[2]) * fg_s1b
                              - fd2_0_c0 * fg_m0b - fd2_1_c0 * fg_m1b;
                acc_g[nt][3] += d8_0_c1 * i2f_fast(d0[3]) * fg_s0b + d8_1_c1 * i2f_fast(d1[3]) * fg_s1b
                              - fd2_0_c1 * fg_m0b - fd2_1_c1 * fg_m1b;

                mma_s8(d0, u00_a, u00_b, u10_a, u10_b, b0_0, b1_0);
                mma_s8(d1, u01_a, u01_b, u11_a, u11_b, b0_1, b1_1);
                acc_u[nt][0] += d8_0_c0 * i2f_fast(d0[0]) * fu_s0a + d8_1_c0 * i2f_fast(d1[0]) * fu_s1a
                              - fd2_0_c0 * fu_m0a - fd2_1_c0 * fu_m1a;
                acc_u[nt][1] += d8_0_c1 * i2f_fast(d0[1]) * fu_s0a + d8_1_c1 * i2f_fast(d1[1]) * fu_s1a
                              - fd2_0_c1 * fu_m0a - fd2_1_c1 * fu_m1a;
                acc_u[nt][2] += d8_0_c0 * i2f_fast(d0[2]) * fu_s0b + d8_1_c0 * i2f_fast(d1[2]) * fu_s1b
                              - fd2_0_c0 * fu_m0b - fd2_1_c0 * fu_m1b;
                acc_u[nt][3] += d8_0_c1 * i2f_fast(d0[3]) * fu_s0b + d8_1_c1 * i2f_fast(d1[3]) * fu_s1b
                              - fd2_0_c1 * fu_m0b - fd2_1_c1 * fu_m1b;
            }
            if (kbx + 1 < nb) {
                __syncthreads();
                if (!aligned16) stage(kbx + 1, nxt);
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            s_work.part[0][wp][r_g][cb + 2 * t]         = acc_g[nt][0];
            s_work.part[0][wp][r_g][cb + 2 * t + 1]     = acc_g[nt][1];
            s_work.part[0][wp][r_g + 8][cb + 2 * t]     = acc_g[nt][2];
            s_work.part[0][wp][r_g + 8][cb + 2 * t + 1] = acc_g[nt][3];
            s_work.part[1][wp][r_g][cb + 2 * t]         = acc_u[nt][0];
            s_work.part[1][wp][r_g][cb + 2 * t + 1]     = acc_u[nt][1];
            s_work.part[1][wp][r_g + 8][cb + 2 * t]     = acc_u[nt][2];
            s_work.part[1][wp][r_g + 8][cb + 2 * t + 1] = acc_u[nt][3];
        }
        __syncthreads();
        gu_reduce_half<TILE_CN>(s_work.part, s_swiglu, half, cn, tid, s_gate, s_up, limit);
        __syncthreads();
    }

    gu_quantize_q8_1<TILE_CN>(s_swiglu, hq, e0, cn, hb, static_cast<int>(blockIdx.x), wp, lane);
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) up_off; (void) gu_row; (void) xq_; (void) hq_;
    (void) gate_scale_; (void) up_scale_; (void) limit; (void) n_embd; (void) n_ff;
#endif
}

// ---- Kernel 2: Hot Down Q4_K / Q5_K INT8 TC (2-stage cp.async.ca) ----

template <bool IsQ5K, int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_down_q45k_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                        size_t down_off, size_t d_row,
                        const TcQ81Block* hq_, float* out_,
                        int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, TcQ5KBlock, TcQ4KBlock>;
    constexpr int kBlkBytes = static_cast<int>(sizeof(Block));
    constexpr int kChunks = kBlkBytes / 16;
    constexpr int kTotalChunks = 16 * kChunks;
    constexpr int NTILES = TILE_CN / 8;

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    union alignas(16) WorkSmem {
        uint8_t w[2][16][kBlkBytes];
        float part[4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ int s_ent[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_ent[tid] = static_cast<int>(grp->ent_slot[e0 + tid]);
    __syncthreads();

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(blob) | down_off) & 15u) == 0u;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const uint8_t* d_base = blob + down_off + static_cast<size_t>(row0) * d_row;
    const int nb = n_ff / 256, hb = n_ff / 32;
    const int j = wp, bq8_offset = 2 * j, qs_off = 16 * bq8_offset + 4 * t;

    auto stage = [&](int kbx, int st) {
        const size_t boff = static_cast<size_t>(kbx) * kBlkBytes;
        if (aligned16) {
#pragma unroll
            for (int i = tid; i < kTotalChunks; i += 128) {
                const int r = i / kChunks, c = i - r * kChunks;
                cp_async16(&s_work.w[st][r][c * 16], d_base + static_cast<size_t>(r) * d_row + boff + c * 16);
            }
            cp_commit();
        } else {
            constexpr int kU16 = kBlkBytes / 2;
            for (int i = tid; i < 16 * kU16; i += 128) {
                const int r = i / kU16, c = i - r * kU16;
                reinterpret_cast<uint16_t*>(s_work.w[st][r])[c] =
                    reinterpret_cast<const uint16_t*>(d_base + static_cast<size_t>(r) * d_row + boff)[c];
            }
        }
    };
    stage(0, 0);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.0f;
    }

#pragma unroll 1
    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1, nxt = cur ^ 1;
        if (aligned16) {
            if (kbx + 1 < nb) {
                stage(kbx + 1, nxt);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const Block* ba = reinterpret_cast<const Block*>(s_work.w[cur][r_g]);
        const Block* bb = reinterpret_cast<const Block*>(s_work.w[cur][r_g + 8]);
        const int* qla = reinterpret_cast<const int*>(ba->qs + qs_off);
        const int* qlb = reinterpret_cast<const int*>(bb->qs + qs_off);
        const int vla0 = qla[0], vla1 = qla[4], vlb0 = qlb[0], vlb1 = qlb[4];
        uint32_t v00_a, v10_a, v01_a, v11_a, v00_b, v10_b, v01_b, v11_b;
        if constexpr (IsQ5K) {
            const int* qha = reinterpret_cast<const int*>(ba->qh + 4 * t);
            const int* qhb = reinterpret_cast<const int*>(bb->qh + 4 * t);
            const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
            const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
            v00_a = static_cast<uint32_t>(vla0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0) << 4) & 0x10101010u);
            v10_a = static_cast<uint32_t>(vla1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1) << 4) & 0x10101010u);
            v01_a = static_cast<uint32_t>((vla0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha0 >> 1) << 4) & 0x10101010u);
            v11_a = static_cast<uint32_t>((vla1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vha1 >> 1) << 4) & 0x10101010u);
            v00_b = static_cast<uint32_t>(vlb0 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0) << 4) & 0x10101010u);
            v10_b = static_cast<uint32_t>(vlb1 & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1) << 4) & 0x10101010u);
            v01_b = static_cast<uint32_t>((vlb0 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb0 >> 1) << 4) & 0x10101010u);
            v11_b = static_cast<uint32_t>((vlb1 >> 4) & 0x0f0f0f0f) | ((static_cast<uint32_t>(vhb1 >> 1) << 4) & 0x10101010u);
        } else {
            v00_a = static_cast<uint32_t>(vla0 & 0x0f0f0f0f);
            v10_a = static_cast<uint32_t>(vla1 & 0x0f0f0f0f);
            v01_a = static_cast<uint32_t>((vla0 >> 4) & 0x0f0f0f0f);
            v11_a = static_cast<uint32_t>((vla1 >> 4) & 0x0f0f0f0f);
            v00_b = static_cast<uint32_t>(vlb0 & 0x0f0f0f0f);
            v10_b = static_cast<uint32_t>(vlb1 & 0x0f0f0f0f);
            v01_b = static_cast<uint32_t>((vlb0 >> 4) & 0x0f0f0f0f);
            v11_b = static_cast<uint32_t>((vlb1 >> 4) & 0x0f0f0f0f);
        }

        int sc0_a, sc1_a, m0_a, m1_a, sc0_b, sc1_b, m0_b, m1_b;
        decode_q45_scales(ba->scales, j, sc0_a, sc1_a, m0_a, m1_a);
        decode_q45_scales(bb->scales, j, sc0_b, sc1_b, m0_b, m1_b);
        const float2 dm_a = __half22float2(ba->dm), dm_b = __half22float2(bb->dm);
        const float fs0a = dm_a.x * i2f_fast(sc0_a), fs1a = dm_a.x * i2f_fast(sc1_a);
        const float fm0a = dm_a.y * i2f_fast(m0_a),  fm1a = dm_a.y * i2f_fast(m1_a);
        const float fs0b = dm_b.x * i2f_fast(sc0_b), fs1b = dm_b.x * i2f_fast(sc1_b);
        const float fm0b = dm_b.y * i2f_fast(m0_b),  fm1b = dm_b.y * i2f_fast(m1_b);

        const int x_blk0 = kbx * 8 + bq8_offset;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            const int cg = cb + r_g;
            const TcQ81Block* xg = (cg < cn) ? (hq + static_cast<size_t>(e0 + cg) * hb + x_blk0) : nullptr;
            const uint32_t b0_0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[0].qs)[t]) : 0u;
            const uint32_t b1_0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[0].qs)[4 + t]) : 0u;
            const uint32_t b0_1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[1].qs)[t]) : 0u;
            const uint32_t b1_1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg[1].qs)[4 + t]) : 0u;

            int d2_0_my = STRATA_DP4A(0x01010101, static_cast<int>(b0_0),
                                      STRATA_DP4A(0x01010101, static_cast<int>(b1_0), 0));
            int d2_1_my = STRATA_DP4A(0x01010101, static_cast<int>(b0_1),
                                      STRATA_DP4A(0x01010101, static_cast<int>(b1_1), 0));
            d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 1);
            d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 2);
            d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 1);
            d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 2);

            const int lc0 = min(2 * t, cn - 1 - cb);
            const int lc1 = min(2 * t + 1, cn - 1 - cb);
            const TcQ81Block* xc0 = hq + static_cast<size_t>(e0 + cb + lc0) * hb + x_blk0;
            const TcQ81Block* xc1 = hq + static_cast<size_t>(e0 + cb + lc1) * hb + x_blk0;
            const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
            const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);
            const float fd2_0_c0 = d8_0_c0 * i2f_fast(__shfl_sync(0xffffffffu, d2_0_my, 4 * lc0));
            const float fd2_0_c1 = d8_0_c1 * i2f_fast(__shfl_sync(0xffffffffu, d2_0_my, 4 * lc1));
            const float fd2_1_c0 = d8_1_c0 * i2f_fast(__shfl_sync(0xffffffffu, d2_1_my, 4 * lc0));
            const float fd2_1_c1 = d8_1_c1 * i2f_fast(__shfl_sync(0xffffffffu, d2_1_my, 4 * lc1));

            int d0[4], d1[4];
            mma_s8(d0, v00_a, v00_b, v10_a, v10_b, b0_0, b1_0);
            mma_s8(d1, v01_a, v01_b, v11_a, v11_b, b0_1, b1_1);
            acc[nt][0] += d8_0_c0 * i2f_fast(d0[0]) * fs0a + d8_1_c0 * i2f_fast(d1[0]) * fs1a
                        - fd2_0_c0 * fm0a - fd2_1_c0 * fm1a;
            acc[nt][1] += d8_0_c1 * i2f_fast(d0[1]) * fs0a + d8_1_c1 * i2f_fast(d1[1]) * fs1a
                        - fd2_0_c1 * fm0a - fd2_1_c1 * fm1a;
            acc[nt][2] += d8_0_c0 * i2f_fast(d0[2]) * fs0b + d8_1_c0 * i2f_fast(d1[2]) * fs1b
                        - fd2_0_c0 * fm0b - fd2_1_c0 * fm1b;
            acc[nt][3] += d8_0_c1 * i2f_fast(d0[3]) * fs0b + d8_1_c1 * i2f_fast(d1[3]) * fs1b
                        - fd2_0_c1 * fm0b - fd2_1_c1 * fm1b;
        }
        if (kbx + 1 < nb) {
            __syncthreads();
            if (!aligned16) stage(kbx + 1, nxt);
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        if (cb >= cn) break;
        s_work.part[wp][r_g][cb + 2 * t]         = acc[nt][0];
        s_work.part[wp][r_g][cb + 2 * t + 1]     = acc[nt][1];
        s_work.part[wp][r_g + 8][cb + 2 * t]     = acc[nt][2];
        s_work.part[wp][r_g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * cn; idx += 128) {
        const int row = idx & 15;
        const int col = idx >> 4;
        out[static_cast<size_t>(s_ent[col]) * n_embd + row0 + row] =
            (s_work.part[0][row][col] + s_work.part[1][row][col]) +
            (s_work.part[2][row][col] + s_work.part[3][row][col]);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) down_off; (void) d_row; (void) hq_; (void) out_;
    (void) n_embd; (void) n_ff;
#endif
}

// ---- Kernel 3: Hot GU Q6_K INT8 TC (2-stage 16B cp.async.ca into 224B SMEM, fused SwiGLU + clamp + Q8_1) ----

template <int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_gu_q6k_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                     size_t up_off, size_t gu_row,
                     const TcQ81Block* xq_, TcQ81Block* hq_,
                     const float* gate_scale_, const float* up_scale_,
                     float limit, int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = TILE_CN / 8;
    constexpr int kQ6KChunks = 14;
    constexpr int kQ6KSlotBytes = kQ6KChunks * 16;  // 224 B (>= max_lead(14) + sizeof(TcQ6KBlock)(210))
    constexpr int kTotalChunks = 16 * kQ6KChunks;   // 224

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT xq = xq_;
    TcQ81Block* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    union alignas(16) WorkSmem {
        uint8_t gu[2][2][16][kQ6KSlotBytes];
        float part[2][4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ float s_swiglu[TILE_CN][32];
    __shared__ int s_tok[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_tok[tid] = static_cast<int>(grp->ent_tok[e0 + tid]);
    __syncthreads();

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(blob) | up_off) & 15u) == 0u) && ((gu_row & 1u) == 0u);
    const int nb = n_embd / 256, x_stride = n_embd / 32, hb = n_ff / 32;
    const int r32 = static_cast<int>(blockIdx.x) * 32;

    const int hs = wp, qhalf = hs >> 1, sub = hs & 1;
    const int bq8_0 = 4 * qhalf + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * qhalf + t, qh_w1 = 8 * qhalf + 4 + t;
    const int vh_shift = 2 * sub, sc_base = 8 * qhalf + 2 * sub;

    for (int half = 0; half < 2; ++half) {
        const int r0 = r32 + half * 16;
        const uint8_t* g_base = blob + static_cast<size_t>(r0) * gu_row;
        const uint8_t* u_base = blob + up_off + static_cast<size_t>(r0) * gu_row;

        auto stage = [&](int kbx, int st) {
            const size_t boff = static_cast<size_t>(kbx) * sizeof(TcQ6KBlock);
            if (aligned16) {
                const bool tail_safe = (r0 + 16 < n_ff) || (kbx + 1 < nb);
                if (tail_safe) {
#pragma unroll
                    for (int i = tid; i < kTotalChunks; i += 128) {
                        const int r = i / kQ6KChunks, c = i - r * kQ6KChunks;
                        const std::uintptr_t ga =
                            reinterpret_cast<std::uintptr_t>(g_base + static_cast<size_t>(r) * gu_row + boff);
                        const std::uintptr_t ua =
                            reinterpret_cast<std::uintptr_t>(u_base + static_cast<size_t>(r) * gu_row + boff);
                        cp_async16(&s_work.gu[st][0][r][c * 16],
                                   reinterpret_cast<const uint8_t*>((ga & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u));
                        cp_async16(&s_work.gu[st][1][r][c * 16],
                                   reinterpret_cast<const uint8_t*>((ua & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u));
                    }
                } else {
                    const uint8_t* g_end = blob + static_cast<size_t>(n_ff) * gu_row;
                    const uint8_t* u_end = blob + up_off + static_cast<size_t>(n_ff) * gu_row;
                    for (int i = tid; i < kTotalChunks; i += 128) {
                        const int r = i / kQ6KChunks, c = i - r * kQ6KChunks;
                        const std::uintptr_t ga =
                            reinterpret_cast<std::uintptr_t>(g_base + static_cast<size_t>(r) * gu_row + boff);
                        const uint8_t* gp =
                            reinterpret_cast<const uint8_t*>((ga & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u);
                        const std::ptrdiff_t gdiff = g_end - gp;
                        const int gsz = (gdiff >= 16) ? 16 : ((gdiff > 0) ? static_cast<int>(gdiff) : 0);
                        cp_async16_z(&s_work.gu[st][0][r][c * 16], gp, gsz);

                        const std::uintptr_t ua =
                            reinterpret_cast<std::uintptr_t>(u_base + static_cast<size_t>(r) * gu_row + boff);
                        const uint8_t* up =
                            reinterpret_cast<const uint8_t*>((ua & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u);
                        const std::ptrdiff_t udiff = u_end - up;
                        const int usz = (udiff >= 16) ? 16 : ((udiff > 0) ? static_cast<int>(udiff) : 0);
                        cp_async16_z(&s_work.gu[st][1][r][c * 16], up, usz);
                    }
                }
                cp_commit();
            } else {
                constexpr int kU16 = static_cast<int>(sizeof(TcQ6KBlock)) / 2;
                for (int i = tid; i < 16 * kU16; i += 128) {
                    const int r = i / kU16, c = i - r * kU16;
                    reinterpret_cast<uint16_t*>(s_work.gu[st][0][r])[c] =
                        reinterpret_cast<const uint16_t*>(g_base + static_cast<size_t>(r) * gu_row + boff)[c];
                    reinterpret_cast<uint16_t*>(s_work.gu[st][1][r])[c] =
                        reinterpret_cast<const uint16_t*>(u_base + static_cast<size_t>(r) * gu_row + boff)[c];
                }
            }
        };
        stage(0, 0);

        float acc_g[NTILES][4], acc_u[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                acc_g[nt][f] = 0.0f;
                acc_u[nt][f] = 0.0f;
            }
        }

#pragma unroll 1
        for (int kbx = 0; kbx < nb; ++kbx) {
            const int cur = kbx & 1, nxt = cur ^ 1;
            if (aligned16) {
                if (kbx + 1 < nb) {
                    stage(kbx + 1, nxt);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
            }
            __syncthreads();

            const size_t boff = static_cast<size_t>(kbx) * sizeof(TcQ6KBlock);
            const int x_blk0 = kbx * 8 + bq8_0;

            // Pass 1 (Gate): unpack gate weights -> run NTILES MMA loop (keeps peak live registers low).
            {
                const int lead_a = aligned16
                    ? static_cast<int>(reinterpret_cast<std::uintptr_t>(g_base + static_cast<size_t>(r_g) * gu_row + boff) & 15u)
                    : 0;
                const int lead_b = aligned16
                    ? static_cast<int>(reinterpret_cast<std::uintptr_t>(g_base + static_cast<size_t>(r_g + 8) * gu_row + boff) & 15u)
                    : 0;
                const TcQ6KBlock* ba = reinterpret_cast<const TcQ6KBlock*>(s_work.gu[cur][0][r_g] + lead_a);
                const TcQ6KBlock* bb = reinterpret_cast<const TcQ6KBlock*>(s_work.gu[cur][0][r_g + 8] + lead_b);
                const int vl_a0 = smem_load_int_b2(ba->ql, ql_w0);
                const int vl_a1 = smem_load_int_b2(ba->ql, ql_w1);
                const int vh_a0 = smem_load_int_b2(ba->qh, qh_w0) >> vh_shift;
                const int vh_a1 = smem_load_int_b2(ba->qh, qh_w1) >> vh_shift;
                const int vl_b0 = smem_load_int_b2(bb->ql, ql_w0);
                const int vl_b1 = smem_load_int_b2(bb->ql, ql_w1);
                const int vh_b0 = smem_load_int_b2(bb->qh, qh_w0) >> vh_shift;
                const int vh_b1 = smem_load_int_b2(bb->qh, qh_w1) >> vh_shift;

                const uint32_t a0_0 = static_cast<uint32_t>(__vsubss4((vl_a0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a0) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a2_0 = static_cast<uint32_t>(__vsubss4((vl_a1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a1) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a1_0 = static_cast<uint32_t>(__vsubss4((vl_b0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b0) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a3_0 = static_cast<uint32_t>(__vsubss4((vl_b1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b1) << 4) & 0x30303030u), 0x20202020));

                const uint32_t a0_1 = static_cast<uint32_t>(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
                const uint32_t a2_1 = static_cast<uint32_t>(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
                const uint32_t a1_1 = static_cast<uint32_t>(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
                const uint32_t a3_1 = static_cast<uint32_t>(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

                const float da = __half2float(ba->d), db = __half2float(bb->d);
                const float sc0_a_lo = da * i2f_fast(ba->scales[sc_base + 0]), sc0_a_hi = da * i2f_fast(ba->scales[sc_base + 1]);
                const float sc1_a_lo = da * i2f_fast(ba->scales[sc_base + 4]), sc1_a_hi = da * i2f_fast(ba->scales[sc_base + 5]);
                const float sc0_b_lo = db * i2f_fast(bb->scales[sc_base + 0]), sc0_b_hi = db * i2f_fast(bb->scales[sc_base + 1]);
                const float sc1_b_lo = db * i2f_fast(bb->scales[sc_base + 4]), sc1_b_hi = db * i2f_fast(bb->scales[sc_base + 5]);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int cb = nt * 8;
                    if (cb >= cn) break;
                    const int cg = cb + r_g;
                    const TcQ81Block* xg0 = (cg < cn) ? (xq + static_cast<size_t>(s_tok[cg]) * x_stride + x_blk0) : nullptr;
                    const TcQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
                    const uint32_t b0_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                    const uint32_t b1_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                    const uint32_t b0_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                    const uint32_t b1_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                    int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
                    mma_s8(d0_lo, a0_0, a1_0, 0u, 0u, b0_0, b1_0);
                    mma_s8(d0_hi, 0u, 0u, a2_0, a3_0, b0_0, b1_0);
                    mma_s8(d1_lo, a0_1, a1_1, 0u, 0u, b0_1, b1_1);
                    mma_s8(d1_hi, 0u, 0u, a2_1, a3_1, b0_1, b1_1);

                    const int c0 = min(cb + 2 * t, cn - 1), c1 = min(cb + 2 * t + 1, cn - 1);
                    const TcQ81Block* xc0 = xq + static_cast<size_t>(s_tok[c0]) * x_stride + x_blk0;
                    const TcQ81Block* xc1 = xq + static_cast<size_t>(s_tok[c1]) * x_stride + x_blk0;
                    const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                    const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

                    acc_g[nt][0] += d8_0_c0 * (i2f_fast(d0_lo[0]) * sc0_a_lo + i2f_fast(d0_hi[0]) * sc0_a_hi) +
                                    d8_1_c0 * (i2f_fast(d1_lo[0]) * sc1_a_lo + i2f_fast(d1_hi[0]) * sc1_a_hi);
                    acc_g[nt][1] += d8_0_c1 * (i2f_fast(d0_lo[1]) * sc0_a_lo + i2f_fast(d0_hi[1]) * sc0_a_hi) +
                                    d8_1_c1 * (i2f_fast(d1_lo[1]) * sc1_a_lo + i2f_fast(d1_hi[1]) * sc1_a_hi);
                    acc_g[nt][2] += d8_0_c0 * (i2f_fast(d0_lo[2]) * sc0_b_lo + i2f_fast(d0_hi[2]) * sc0_b_hi) +
                                    d8_1_c0 * (i2f_fast(d1_lo[2]) * sc1_b_lo + i2f_fast(d1_hi[2]) * sc1_b_hi);
                    acc_g[nt][3] += d8_0_c1 * (i2f_fast(d0_lo[3]) * sc0_b_lo + i2f_fast(d0_hi[3]) * sc0_b_hi) +
                                    d8_1_c1 * (i2f_fast(d1_lo[3]) * sc1_b_lo + i2f_fast(d1_hi[3]) * sc1_b_hi);
                }
            }

            // Pass 2 (Up): unpack up weights -> run NTILES MMA loop (cp.async of kbx+1 overlaps both passes).
            {
                const int lead_a = aligned16
                    ? static_cast<int>(reinterpret_cast<std::uintptr_t>(u_base + static_cast<size_t>(r_g) * gu_row + boff) & 15u)
                    : 0;
                const int lead_b = aligned16
                    ? static_cast<int>(reinterpret_cast<std::uintptr_t>(u_base + static_cast<size_t>(r_g + 8) * gu_row + boff) & 15u)
                    : 0;
                const TcQ6KBlock* ba = reinterpret_cast<const TcQ6KBlock*>(s_work.gu[cur][1][r_g] + lead_a);
                const TcQ6KBlock* bb = reinterpret_cast<const TcQ6KBlock*>(s_work.gu[cur][1][r_g + 8] + lead_b);
                const int vl_a0 = smem_load_int_b2(ba->ql, ql_w0);
                const int vl_a1 = smem_load_int_b2(ba->ql, ql_w1);
                const int vh_a0 = smem_load_int_b2(ba->qh, qh_w0) >> vh_shift;
                const int vh_a1 = smem_load_int_b2(ba->qh, qh_w1) >> vh_shift;
                const int vl_b0 = smem_load_int_b2(bb->ql, ql_w0);
                const int vl_b1 = smem_load_int_b2(bb->ql, ql_w1);
                const int vh_b0 = smem_load_int_b2(bb->qh, qh_w0) >> vh_shift;
                const int vh_b1 = smem_load_int_b2(bb->qh, qh_w1) >> vh_shift;

                const uint32_t a0_0 = static_cast<uint32_t>(__vsubss4((vl_a0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a0) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a2_0 = static_cast<uint32_t>(__vsubss4((vl_a1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a1) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a1_0 = static_cast<uint32_t>(__vsubss4((vl_b0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b0) << 4) & 0x30303030u), 0x20202020));
                const uint32_t a3_0 = static_cast<uint32_t>(__vsubss4((vl_b1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b1) << 4) & 0x30303030u), 0x20202020));

                const uint32_t a0_1 = static_cast<uint32_t>(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
                const uint32_t a2_1 = static_cast<uint32_t>(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
                const uint32_t a1_1 = static_cast<uint32_t>(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
                const uint32_t a3_1 = static_cast<uint32_t>(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

                const float da = __half2float(ba->d), db = __half2float(bb->d);
                const float sc0_a_lo = da * i2f_fast(ba->scales[sc_base + 0]), sc0_a_hi = da * i2f_fast(ba->scales[sc_base + 1]);
                const float sc1_a_lo = da * i2f_fast(ba->scales[sc_base + 4]), sc1_a_hi = da * i2f_fast(ba->scales[sc_base + 5]);
                const float sc0_b_lo = db * i2f_fast(bb->scales[sc_base + 0]), sc0_b_hi = db * i2f_fast(bb->scales[sc_base + 1]);
                const float sc1_b_lo = db * i2f_fast(bb->scales[sc_base + 4]), sc1_b_hi = db * i2f_fast(bb->scales[sc_base + 5]);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int cb = nt * 8;
                    if (cb >= cn) break;
                    const int cg = cb + r_g;
                    const TcQ81Block* xg0 = (cg < cn) ? (xq + static_cast<size_t>(s_tok[cg]) * x_stride + x_blk0) : nullptr;
                    const TcQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
                    const uint32_t b0_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                    const uint32_t b1_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                    const uint32_t b0_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                    const uint32_t b1_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                    int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
                    mma_s8(d0_lo, a0_0, a1_0, 0u, 0u, b0_0, b1_0);
                    mma_s8(d0_hi, 0u, 0u, a2_0, a3_0, b0_0, b1_0);
                    mma_s8(d1_lo, a0_1, a1_1, 0u, 0u, b0_1, b1_1);
                    mma_s8(d1_hi, 0u, 0u, a2_1, a3_1, b0_1, b1_1);

                    const int c0 = min(cb + 2 * t, cn - 1), c1 = min(cb + 2 * t + 1, cn - 1);
                    const TcQ81Block* xc0 = xq + static_cast<size_t>(s_tok[c0]) * x_stride + x_blk0;
                    const TcQ81Block* xc1 = xq + static_cast<size_t>(s_tok[c1]) * x_stride + x_blk0;
                    const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                    const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

                    acc_u[nt][0] += d8_0_c0 * (i2f_fast(d0_lo[0]) * sc0_a_lo + i2f_fast(d0_hi[0]) * sc0_a_hi) +
                                    d8_1_c0 * (i2f_fast(d1_lo[0]) * sc1_a_lo + i2f_fast(d1_hi[0]) * sc1_a_hi);
                    acc_u[nt][1] += d8_0_c1 * (i2f_fast(d0_lo[1]) * sc0_a_lo + i2f_fast(d0_hi[1]) * sc0_a_hi) +
                                    d8_1_c1 * (i2f_fast(d1_lo[1]) * sc1_a_lo + i2f_fast(d1_hi[1]) * sc1_a_hi);
                    acc_u[nt][2] += d8_0_c0 * (i2f_fast(d0_lo[2]) * sc0_b_lo + i2f_fast(d0_hi[2]) * sc0_b_hi) +
                                    d8_1_c0 * (i2f_fast(d1_lo[2]) * sc1_b_lo + i2f_fast(d1_hi[2]) * sc1_b_hi);
                    acc_u[nt][3] += d8_0_c1 * (i2f_fast(d0_lo[3]) * sc0_b_lo + i2f_fast(d0_hi[3]) * sc0_b_hi) +
                                    d8_1_c1 * (i2f_fast(d1_lo[3]) * sc1_b_lo + i2f_fast(d1_hi[3]) * sc1_b_hi);
                }
            }
            if (kbx + 1 < nb) {
                __syncthreads();
                if (!aligned16) stage(kbx + 1, nxt);
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            s_work.part[0][wp][r_g][cb + 2 * t]         = acc_g[nt][0];
            s_work.part[0][wp][r_g][cb + 2 * t + 1]     = acc_g[nt][1];
            s_work.part[0][wp][r_g + 8][cb + 2 * t]     = acc_g[nt][2];
            s_work.part[0][wp][r_g + 8][cb + 2 * t + 1] = acc_g[nt][3];
            s_work.part[1][wp][r_g][cb + 2 * t]         = acc_u[nt][0];
            s_work.part[1][wp][r_g][cb + 2 * t + 1]     = acc_u[nt][1];
            s_work.part[1][wp][r_g + 8][cb + 2 * t]     = acc_u[nt][2];
            s_work.part[1][wp][r_g + 8][cb + 2 * t + 1] = acc_u[nt][3];
        }
        __syncthreads();
        gu_reduce_half<TILE_CN>(s_work.part, s_swiglu, half, cn, tid, s_gate, s_up, limit);
        __syncthreads();
    }

    gu_quantize_q8_1<TILE_CN>(s_swiglu, hq, e0, cn, hb, static_cast<int>(blockIdx.x), wp, lane);
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) up_off; (void) gu_row; (void) xq_; (void) hq_;
    (void) gate_scale_; (void) up_scale_; (void) limit; (void) n_embd; (void) n_ff;
#endif
}

// ---- Kernel 4: Hot Down Q6_K INT8 TC (2-stage 16B cp.async.ca into 224B SMEM, arbitrary n_ff % 256 == 0) ----

template <int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_down_q6k_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                       size_t down_off, size_t d_row,
                       const TcQ81Block* hq_, float* out_,
                       int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = TILE_CN / 8;
    constexpr int kQ6KChunks = 14;
    constexpr int kQ6KSlotBytes = kQ6KChunks * 16;  // 224 B (>= max_lead(14) + sizeof(TcQ6KBlock)(210))
    constexpr int kTotalChunks = 16 * kQ6KChunks;   // 224

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    union alignas(16) WorkSmem {
        uint8_t w[2][16][kQ6KSlotBytes];
        float part[4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ int s_ent[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_ent[tid] = static_cast<int>(grp->ent_slot[e0 + tid]);
    __syncthreads();

    const uint8_t* d_mat = static_cast<const uint8_t*>(table[expert]) + down_off;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const uint8_t* d_base = d_mat + static_cast<size_t>(row0) * d_row;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(d_mat) & 15u) == 0u) && ((d_row & 1u) == 0u);
    const int nb = n_ff / 256, hb = n_ff / 32;
    const int hs = wp, qhalf = hs >> 1, sub = hs & 1;
    const int bq8_0 = 4 * qhalf + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * qhalf + t, qh_w1 = 8 * qhalf + 4 + t;
    const int vh_shift = 2 * sub, sc_base = 8 * qhalf + 2 * sub;

    auto stage = [&](int kbx, int st) {
        const size_t boff = static_cast<size_t>(kbx) * sizeof(TcQ6KBlock);
        if (aligned16) {
            const bool tail_safe = (row0 + 16 < n_embd) || (kbx + 1 < nb);
            if (tail_safe) {
#pragma unroll
                for (int i = tid; i < kTotalChunks; i += 128) {
                    const int r = i / kQ6KChunks, c = i - r * kQ6KChunks;
                    const std::uintptr_t da =
                        reinterpret_cast<std::uintptr_t>(d_base + static_cast<size_t>(r) * d_row + boff);
                    cp_async16(&s_work.w[st][r][c * 16],
                               reinterpret_cast<const uint8_t*>((da & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u));
                }
            } else {
                const uint8_t* d_end = d_mat + static_cast<size_t>(n_embd) * d_row;
                for (int i = tid; i < kTotalChunks; i += 128) {
                    const int r = i / kQ6KChunks, c = i - r * kQ6KChunks;
                    const std::uintptr_t da =
                        reinterpret_cast<std::uintptr_t>(d_base + static_cast<size_t>(r) * d_row + boff);
                    const uint8_t* dp =
                        reinterpret_cast<const uint8_t*>((da & ~std::uintptr_t(15)) + static_cast<size_t>(c) * 16u);
                    const std::ptrdiff_t diff = d_end - dp;
                    const int sz = (diff >= 16) ? 16 : ((diff > 0) ? static_cast<int>(diff) : 0);
                    cp_async16_z(&s_work.w[st][r][c * 16], dp, sz);
                }
            }
            cp_commit();
        } else {
            constexpr int kU16 = static_cast<int>(sizeof(TcQ6KBlock)) / 2;
            for (int i = tid; i < 16 * kU16; i += 128) {
                const int r = i / kU16, c = i - r * kU16;
                reinterpret_cast<uint16_t*>(s_work.w[st][r])[c] =
                    reinterpret_cast<const uint16_t*>(d_base + static_cast<size_t>(r) * d_row + boff)[c];
            }
        }
    };
    stage(0, 0);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.0f;
    }

#pragma unroll 1
    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1, nxt = cur ^ 1;
        if (aligned16) {
            if (kbx + 1 < nb) {
                stage(kbx + 1, nxt);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const size_t boff = static_cast<size_t>(kbx) * sizeof(TcQ6KBlock);
        const int lead_a = aligned16
            ? static_cast<int>(reinterpret_cast<std::uintptr_t>(d_base + static_cast<size_t>(r_g) * d_row + boff) & 15u)
            : 0;
        const int lead_b = aligned16
            ? static_cast<int>(reinterpret_cast<std::uintptr_t>(d_base + static_cast<size_t>(r_g + 8) * d_row + boff) & 15u)
            : 0;
        const TcQ6KBlock* ba = reinterpret_cast<const TcQ6KBlock*>(s_work.w[cur][r_g] + lead_a);
        const TcQ6KBlock* bb = reinterpret_cast<const TcQ6KBlock*>(s_work.w[cur][r_g + 8] + lead_b);
        const int vl_a0 = smem_load_int_b2(ba->ql, ql_w0);
        const int vl_a1 = smem_load_int_b2(ba->ql, ql_w1);
        const int vh_a0 = smem_load_int_b2(ba->qh, qh_w0) >> vh_shift;
        const int vh_a1 = smem_load_int_b2(ba->qh, qh_w1) >> vh_shift;
        const int vl_b0 = smem_load_int_b2(bb->ql, ql_w0);
        const int vl_b1 = smem_load_int_b2(bb->ql, ql_w1);
        const int vh_b0 = smem_load_int_b2(bb->qh, qh_w0) >> vh_shift;
        const int vh_b1 = smem_load_int_b2(bb->qh, qh_w1) >> vh_shift;

        const uint32_t a0_0 = static_cast<uint32_t>(__vsubss4((vl_a0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a0) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a2_0 = static_cast<uint32_t>(__vsubss4((vl_a1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_a1) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a1_0 = static_cast<uint32_t>(__vsubss4((vl_b0 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b0) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a3_0 = static_cast<uint32_t>(__vsubss4((vl_b1 & 0x0f0f0f0f) | static_cast<int>((static_cast<uint32_t>(vh_b1) << 4) & 0x30303030u), 0x20202020));

        const uint32_t a0_1 = static_cast<uint32_t>(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
        const uint32_t a2_1 = static_cast<uint32_t>(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
        const uint32_t a1_1 = static_cast<uint32_t>(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
        const uint32_t a3_1 = static_cast<uint32_t>(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

        const float da = __half2float(ba->d), db = __half2float(bb->d);
        const float sc0_a_lo = da * i2f_fast(ba->scales[sc_base + 0]), sc0_a_hi = da * i2f_fast(ba->scales[sc_base + 1]);
        const float sc1_a_lo = da * i2f_fast(ba->scales[sc_base + 4]), sc1_a_hi = da * i2f_fast(ba->scales[sc_base + 5]);
        const float sc0_b_lo = db * i2f_fast(bb->scales[sc_base + 0]), sc0_b_hi = db * i2f_fast(bb->scales[sc_base + 1]);
        const float sc1_b_lo = db * i2f_fast(bb->scales[sc_base + 4]), sc1_b_hi = db * i2f_fast(bb->scales[sc_base + 5]);

        const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            const int cg = cb + r_g;
            const TcQ81Block* xg0 = (cg < cn) ? (hq + static_cast<size_t>(e0 + cg) * hb + x_blk0) : nullptr;
            const TcQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
            const uint32_t b0_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
            const uint32_t b1_0 = xg0 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
            const uint32_t b0_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
            const uint32_t b1_1 = xg1 ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

            int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
            mma_s8(d0_lo, a0_0, a1_0, 0u, 0u, b0_0, b1_0);
            mma_s8(d0_hi, 0u, 0u, a2_0, a3_0, b0_0, b1_0);
            mma_s8(d1_lo, a0_1, a1_1, 0u, 0u, b0_1, b1_1);
            mma_s8(d1_hi, 0u, 0u, a2_1, a3_1, b0_1, b1_1);

            const int c0 = min(cb + 2 * t, cn - 1), c1 = min(cb + 2 * t + 1, cn - 1);
            const TcQ81Block* xc0 = hq + static_cast<size_t>(e0 + c0) * hb + x_blk0;
            const TcQ81Block* xc1 = hq + static_cast<size_t>(e0 + c1) * hb + x_blk0;
            const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
            const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

            acc[nt][0] += d8_0_c0 * (i2f_fast(d0_lo[0]) * sc0_a_lo + i2f_fast(d0_hi[0]) * sc0_a_hi) +
                          d8_1_c0 * (i2f_fast(d1_lo[0]) * sc1_a_lo + i2f_fast(d1_hi[0]) * sc1_a_hi);
            acc[nt][1] += d8_0_c1 * (i2f_fast(d0_lo[1]) * sc0_a_lo + i2f_fast(d0_hi[1]) * sc0_a_hi) +
                          d8_1_c1 * (i2f_fast(d1_lo[1]) * sc1_a_lo + i2f_fast(d1_hi[1]) * sc1_a_hi);
            acc[nt][2] += d8_0_c0 * (i2f_fast(d0_lo[2]) * sc0_b_lo + i2f_fast(d0_hi[2]) * sc0_b_hi) +
                          d8_1_c0 * (i2f_fast(d1_lo[2]) * sc1_b_lo + i2f_fast(d1_hi[2]) * sc1_b_hi);
            acc[nt][3] += d8_0_c1 * (i2f_fast(d0_lo[3]) * sc0_b_lo + i2f_fast(d0_hi[3]) * sc0_b_hi) +
                          d8_1_c1 * (i2f_fast(d1_lo[3]) * sc1_b_lo + i2f_fast(d1_hi[3]) * sc1_b_hi);
        }
        if (kbx + 1 < nb) {
            __syncthreads();
            if (!aligned16) stage(kbx + 1, nxt);
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        if (cb >= cn) break;
        s_work.part[wp][r_g][cb + 2 * t]         = acc[nt][0];
        s_work.part[wp][r_g][cb + 2 * t + 1]     = acc[nt][1];
        s_work.part[wp][r_g + 8][cb + 2 * t]     = acc[nt][2];
        s_work.part[wp][r_g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * cn; idx += 128) {
        const int row = idx & 15;
        const int col = idx >> 4;
        out[static_cast<size_t>(s_ent[col]) * n_embd + row0 + row] =
            (s_work.part[0][row][col] + s_work.part[1][row][col]) +
            (s_work.part[2][row][col] + s_work.part[3][row][col]);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) down_off; (void) d_row; (void) hq_; (void) out_;
    (void) n_embd; (void) n_ff;
#endif
}

// ---- Kernel 5: Hot GU Q8_0 INT8 TC (2-stage 8-block 272B cp.async.ca SMEM, fused SwiGLU + clamp + Q8_1) ----

template <int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_gu_q80_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                     size_t up_off, size_t gu_row,
                     const TcQ81Block* xq_, TcQ81Block* hq_,
                     const float* gate_scale_, const float* up_scale_,
                     float limit, int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = TILE_CN / 8;
    constexpr int kQ80Step = 8;
    constexpr int kQ80RowBytes = kQ80Step * static_cast<int>(sizeof(TcQ80Block));  // 272 B = 17 x 16 B
    constexpr int kQ80Chunks = kQ80RowBytes / 16;                                  // 17
    constexpr int kTotalChunks = 16 * kQ80Chunks;                                  // 272
    static_assert(kQ80RowBytes == 272 && kQ80Chunks == 17);

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT xq = xq_;
    TcQ81Block* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    union alignas(16) WorkSmem {
        uint8_t gu[2][2][16][kQ80RowBytes];  // 2 stages x {gate,up} x 16 rows x 272 B = 17,408 B
        float part[2][4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ float s_swiglu[TILE_CN][32];
    __shared__ int s_tok[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_tok[tid] = static_cast<int>(grp->ent_tok[e0 + tid]);
    __syncthreads();

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const int nb = n_embd / 32, x_stride = nb, hb = n_ff / 32;
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(blob) | up_off | gu_row) & 15u) == 0u) && ((nb & 7) == 0);
    const int r32 = static_cast<int>(blockIdx.x) * 32;

    for (int half = 0; half < 2; ++half) {
        const int r0 = r32 + half * 16;
        const uint8_t* g_base = blob + static_cast<size_t>(r0) * gu_row;
        const uint8_t* u_base = blob + up_off + static_cast<size_t>(r0) * gu_row;

        auto stage = [&](int k0, int st) {
            const size_t boff = static_cast<size_t>(k0) * sizeof(TcQ80Block);
            if (aligned16) {
#pragma unroll
                for (int i = tid; i < kTotalChunks; i += 128) {
                    const int r = i / kQ80Chunks, c = i - r * kQ80Chunks;
                    cp_async16(&s_work.gu[st][0][r][c * 16], g_base + static_cast<size_t>(r) * gu_row + boff + c * 16);
                    cp_async16(&s_work.gu[st][1][r][c * 16], u_base + static_cast<size_t>(r) * gu_row + boff + c * 16);
                }
                cp_commit();
            } else {
                const int rem = min(kQ80Step, nb - k0);
                const int n16 = rem * 17;  // 17 uint16_t words = 34 B per TcQ80Block
                for (int i = tid; i < 16 * n16; i += 128) {
                    const int r = i / n16, c = i - r * n16;
                    reinterpret_cast<uint16_t*>(s_work.gu[st][0][r])[c] =
                        reinterpret_cast<const uint16_t*>(g_base + static_cast<size_t>(r) * gu_row + boff)[c];
                    reinterpret_cast<uint16_t*>(s_work.gu[st][1][r])[c] =
                        reinterpret_cast<const uint16_t*>(u_base + static_cast<size_t>(r) * gu_row + boff)[c];
                }
            }
        };
        stage(0, 0);

        float acc_g[NTILES][4], acc_u[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                acc_g[nt][f] = 0.0f;
                acc_u[nt][f] = 0.0f;
            }
        }

#pragma unroll 1
        for (int k0 = 0; k0 < nb; k0 += kQ80Step) {
            const int cur = (k0 >> 3) & 1, nxt = cur ^ 1;
            if (aligned16) {
                if (k0 + kQ80Step < nb) {
                    stage(k0 + kQ80Step, nxt);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
            }
            __syncthreads();

            const int rem = aligned16 ? kQ80Step : min(kQ80Step, nb - k0);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int blk = wp + 4 * b;
                if (blk >= rem) break;
                const uint8_t* pga = s_work.gu[cur][0][r_g]     + blk * static_cast<int>(sizeof(TcQ80Block));
                const uint8_t* pgb = s_work.gu[cur][0][r_g + 8] + blk * static_cast<int>(sizeof(TcQ80Block));
                const uint32_t ga0 = static_cast<uint32_t>(smem_load_int_b2(pga + 2, t));
                const uint32_t ga2 = static_cast<uint32_t>(smem_load_int_b2(pga + 2, 4 + t));
                const uint32_t ga1 = static_cast<uint32_t>(smem_load_int_b2(pgb + 2, t));
                const uint32_t ga3 = static_cast<uint32_t>(smem_load_int_b2(pgb + 2, 4 + t));
                const float gda = __half2float(*reinterpret_cast<const __half*>(pga));
                const float gdb = __half2float(*reinterpret_cast<const __half*>(pgb));

                const uint8_t* pua = s_work.gu[cur][1][r_g]     + blk * static_cast<int>(sizeof(TcQ80Block));
                const uint8_t* pub = s_work.gu[cur][1][r_g + 8] + blk * static_cast<int>(sizeof(TcQ80Block));
                const uint32_t ua0 = static_cast<uint32_t>(smem_load_int_b2(pua + 2, t));
                const uint32_t ua2 = static_cast<uint32_t>(smem_load_int_b2(pua + 2, 4 + t));
                const uint32_t ua1 = static_cast<uint32_t>(smem_load_int_b2(pub + 2, t));
                const uint32_t ua3 = static_cast<uint32_t>(smem_load_int_b2(pub + 2, 4 + t));
                const float uda = __half2float(*reinterpret_cast<const __half*>(pua));
                const float udb = __half2float(*reinterpret_cast<const __half*>(pub));

                const int x_blk = k0 + blk;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int cb = nt * 8;
                    if (cb >= cn) break;
                    const int cg = cb + r_g;
                    const TcQ81Block* xg = (cg < cn) ? (xq + static_cast<size_t>(s_tok[cg]) * x_stride + x_blk) : nullptr;
                    const uint32_t b0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
                    const uint32_t b1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;

                    const int c0 = min(cb + 2 * t, cn - 1), c1 = min(cb + 2 * t + 1, cn - 1);
                    const float d8_c0 = __low2float(xq[static_cast<size_t>(s_tok[c0]) * x_stride + x_blk].ds);
                    const float d8_c1 = __low2float(xq[static_cast<size_t>(s_tok[c1]) * x_stride + x_blk].ds);

                    int d[4];
                    mma_s8(d, ga0, ga1, ga2, ga3, b0, b1);
                    acc_g[nt][0] += (gda * d8_c0) * i2f_fast(d[0]);
                    acc_g[nt][1] += (gda * d8_c1) * i2f_fast(d[1]);
                    acc_g[nt][2] += (gdb * d8_c0) * i2f_fast(d[2]);
                    acc_g[nt][3] += (gdb * d8_c1) * i2f_fast(d[3]);

                    mma_s8(d, ua0, ua1, ua2, ua3, b0, b1);
                    acc_u[nt][0] += (uda * d8_c0) * i2f_fast(d[0]);
                    acc_u[nt][1] += (uda * d8_c1) * i2f_fast(d[1]);
                    acc_u[nt][2] += (udb * d8_c0) * i2f_fast(d[2]);
                    acc_u[nt][3] += (udb * d8_c1) * i2f_fast(d[3]);
                }
            }
            if (k0 + kQ80Step < nb) {
                __syncthreads();
                if (!aligned16) stage(k0 + kQ80Step, nxt);
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            s_work.part[0][wp][r_g][cb + 2 * t]         = acc_g[nt][0];
            s_work.part[0][wp][r_g][cb + 2 * t + 1]     = acc_g[nt][1];
            s_work.part[0][wp][r_g + 8][cb + 2 * t]     = acc_g[nt][2];
            s_work.part[0][wp][r_g + 8][cb + 2 * t + 1] = acc_g[nt][3];
            s_work.part[1][wp][r_g][cb + 2 * t]         = acc_u[nt][0];
            s_work.part[1][wp][r_g][cb + 2 * t + 1]     = acc_u[nt][1];
            s_work.part[1][wp][r_g + 8][cb + 2 * t]     = acc_u[nt][2];
            s_work.part[1][wp][r_g + 8][cb + 2 * t + 1] = acc_u[nt][3];
        }
        __syncthreads();
        gu_reduce_half<TILE_CN>(s_work.part, s_swiglu, half, cn, tid, s_gate, s_up, limit);
        __syncthreads();
    }

    gu_quantize_q8_1<TILE_CN>(s_swiglu, hq, e0, cn, hb, static_cast<int>(blockIdx.x), wp, lane);
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) up_off; (void) gu_row; (void) xq_; (void) hq_;
    (void) gate_scale_; (void) up_scale_; (void) limit; (void) n_embd; (void) n_ff;
#endif
}

// ---- Kernel 6: Hot Down Q8_0 INT8 TC (2-stage 8-block 272B cp.async.ca SMEM) ----

template <int TILE_CN>
__global__ void __launch_bounds__(128, 4)
hyb_tc_down_q80_kernel(const void* const* table_, const PolyMoeGroups* grp_,
                       size_t down_off, size_t d_row,
                       const TcQ81Block* hq_, float* out_,
                       int n_embd, int n_ff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = TILE_CN / 8;
    constexpr int kQ80Step = 8;
    constexpr int kQ80RowBytes = kQ80Step * static_cast<int>(sizeof(TcQ80Block));  // 272 B = 17 x 16 B
    constexpr int kQ80Chunks = kQ80RowBytes / 16;                                  // 17
    constexpr int kTotalChunks = 16 * kQ80Chunks;                                  // 272
    static_assert(kQ80RowBytes == 272 && kQ80Chunks == 17);

    pdl_trigger();
    pdl_wait();

    const void* const* STRATA_PDL_RESTRICT table = table_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const TcQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    union alignas(16) WorkSmem {
        uint8_t w[2][16][kQ80RowBytes];  // 2 stages x 16 rows x 272 B = 8,704 B
        float part[4][16][TILE_CN];
    };
    __shared__ WorkSmem s_work;
    __shared__ int s_ent[TILE_CN];

    const int g = static_cast<int>(blockIdx.y);
    if (g >= grp->n_groups) return;
    const int e0 = static_cast<int>(grp->grp_start[g]);
    const int e1 = static_cast<int>(grp->grp_start[g + 1]);
    const int cn = e1 - e0;
    if (cn <= 0) return;
    const int expert = grp->grp_expert[g];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, r_g = lane >> 2, t = lane & 3;
    if (tid < cn) s_ent[tid] = static_cast<int>(grp->ent_slot[e0 + tid]);
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const uint8_t* d_base = static_cast<const uint8_t*>(table[expert]) + down_off + static_cast<size_t>(row0) * d_row;
    const int nb = n_ff / 32, hb = nb;
    const bool aligned16 = (((reinterpret_cast<std::uintptr_t>(d_base) | d_row) & 15u) == 0u) && ((nb & 7) == 0);

    auto stage = [&](int k0, int st) {
        const size_t boff = static_cast<size_t>(k0) * sizeof(TcQ80Block);
        if (aligned16) {
#pragma unroll
            for (int i = tid; i < kTotalChunks; i += 128) {
                const int r = i / kQ80Chunks, c = i - r * kQ80Chunks;
                cp_async16(&s_work.w[st][r][c * 16], d_base + static_cast<size_t>(r) * d_row + boff + c * 16);
            }
            cp_commit();
        } else {
            const int rem = min(kQ80Step, nb - k0);
            const int n16 = rem * 17;  // 17 uint16_t words = 34 B per TcQ80Block
            for (int i = tid; i < 16 * n16; i += 128) {
                const int r = i / n16, c = i - r * n16;
                reinterpret_cast<uint16_t*>(s_work.w[st][r])[c] =
                    reinterpret_cast<const uint16_t*>(d_base + static_cast<size_t>(r) * d_row + boff)[c];
            }
        }
    };
    stage(0, 0);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.0f;
    }

#pragma unroll 1
    for (int k0 = 0; k0 < nb; k0 += kQ80Step) {
        const int cur = (k0 >> 3) & 1, nxt = cur ^ 1;
        if (aligned16) {
            if (k0 + kQ80Step < nb) {
                stage(k0 + kQ80Step, nxt);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int rem = aligned16 ? kQ80Step : min(kQ80Step, nb - k0);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int blk = wp + 4 * b;
            if (blk >= rem) break;
            const uint8_t* pa = s_work.w[cur][r_g]     + blk * static_cast<int>(sizeof(TcQ80Block));
            const uint8_t* pb = s_work.w[cur][r_g + 8] + blk * static_cast<int>(sizeof(TcQ80Block));
            const uint32_t a0 = static_cast<uint32_t>(smem_load_int_b2(pa + 2, t));
            const uint32_t a2 = static_cast<uint32_t>(smem_load_int_b2(pa + 2, 4 + t));
            const uint32_t a1 = static_cast<uint32_t>(smem_load_int_b2(pb + 2, t));
            const uint32_t a3 = static_cast<uint32_t>(smem_load_int_b2(pb + 2, 4 + t));
            const float da = __half2float(*reinterpret_cast<const half*>(pa));
            const float db = __half2float(*reinterpret_cast<const half*>(pb));

            const int x_blk = k0 + blk;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = nt * 8;
                if (cb >= cn) break;
                const int cg = cb + r_g;
                const TcQ81Block* xg = (cg < cn) ? (hq + static_cast<size_t>(e0 + cg) * hb + x_blk) : nullptr;
                const uint32_t b0 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
                const uint32_t b1 = xg ? static_cast<uint32_t>(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;

                const int c0 = min(cb + 2 * t, cn - 1), c1 = min(cb + 2 * t + 1, cn - 1);
                const float d8_c0 = __low2float(hq[static_cast<size_t>(e0 + c0) * hb + x_blk].ds);
                const float d8_c1 = __low2float(hq[static_cast<size_t>(e0 + c1) * hb + x_blk].ds);

                int d[4];
                mma_s8(d, a0, a1, a2, a3, b0, b1);

                acc[nt][0] += (da * d8_c0) * i2f_fast(d[0]);
                acc[nt][1] += (da * d8_c1) * i2f_fast(d[1]);
                acc[nt][2] += (db * d8_c0) * i2f_fast(d[2]);
                acc[nt][3] += (db * d8_c1) * i2f_fast(d[3]);
            }
        }
        if (k0 + kQ80Step < nb) {
            __syncthreads();
            if (!aligned16) stage(k0 + kQ80Step, nxt);
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        if (cb >= cn) break;
        s_work.part[wp][r_g][cb + 2 * t]         = acc[nt][0];
        s_work.part[wp][r_g][cb + 2 * t + 1]     = acc[nt][1];
        s_work.part[wp][r_g + 8][cb + 2 * t]     = acc[nt][2];
        s_work.part[wp][r_g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * cn; idx += 128) {
        const int row = idx & 15;
        const int col = idx >> 4;
        out[static_cast<size_t>(s_ent[col]) * n_embd + row0 + row] =
            (s_work.part[0][row][col] + s_work.part[1][row][col]) +
            (s_work.part[2][row][col] + s_work.part[3][row][col]);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) table_; (void) grp_; (void) down_off; (void) d_row; (void) hq_; (void) out_;
    (void) n_embd; (void) n_ff;
#endif
}

template <int TILE_CN>
void launch_tc_gu(int gu_type, dim3 grid, cudaStream_t s,
                  const void* const* table, const PolyMoeGroups* grp,
                  size_t up_off, size_t gu_row, const TcQ81Block* xq, TcQ81Block* hq,
                  const float* gate_scale, const float* up_scale,
                  float limit, int n_embd, int n_ff) {
    switch (gu_type) {
        case 12:
            launch_pdl(hyb_tc_gu_q45k_kernel<false, TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, n_embd, n_ff);
            check_launch("hyb_tc_gu_q4k_kernel");
            break;
        case 13:
            launch_pdl(hyb_tc_gu_q45k_kernel<true, TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, n_embd, n_ff);
            check_launch("hyb_tc_gu_q5k_kernel");
            break;
        case 14:
            launch_pdl(hyb_tc_gu_q6k_kernel<TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, n_embd, n_ff);
            check_launch("hyb_tc_gu_q6k_kernel");
            break;
        case 8:
            launch_pdl(hyb_tc_gu_q80_kernel<TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, n_embd, n_ff);
            check_launch("hyb_tc_gu_q80_kernel");
            break;
        default:
            break;
    }
}

template <int TILE_CN>
void launch_tc_down(int d_type, dim3 grid, cudaStream_t s,
                    const void* const* table, const PolyMoeGroups* grp,
                    size_t down_off, size_t d_row, const TcQ81Block* hq, float* out,
                    int n_embd, int n_ff) {
    switch (d_type) {
        case 12:
            launch_pdl(hyb_tc_down_q45k_kernel<false, TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, down_off, d_row, hq, out, n_embd, n_ff);
            check_launch("hyb_tc_down_q4k_kernel");
            break;
        case 13:
            launch_pdl(hyb_tc_down_q45k_kernel<true, TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, down_off, d_row, hq, out, n_embd, n_ff);
            check_launch("hyb_tc_down_q5k_kernel");
            break;
        case 14:
            launch_pdl(hyb_tc_down_q6k_kernel<TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, down_off, d_row, hq, out, n_embd, n_ff);
            check_launch("hyb_tc_down_q6k_kernel");
            break;
        case 8:
            launch_pdl(hyb_tc_down_q80_kernel<TILE_CN>, grid, dim3(128), 0, s,
                       table, grp, down_off, d_row, hq, out, n_embd, n_ff);
            check_launch("hyb_tc_down_q80_kernel");
            break;
        default:
            break;
    }
}

bool device_sm80_ok(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    int major = 0;
    bool ok = false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
        int prev = dev;
        if (cudaGetDevice(&prev) == cudaSuccess) {
            bool restore = false;
            bool switched = true;
            if (prev != dev) {
                if (cudaSetDevice(dev) == cudaSuccess) {
                    restore = true;
                } else {
                    switched = false;
                }
            }
            if (switched) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, hyb_tc_gu_q45k_kernel<false, 32>) == cudaSuccess) {
                    // Require compiled PTX & binary >= sm_80 so sm_75-only builds on SM80+ GPUs never hit __trap().
                    ok = (attr.ptxVersion >= 80 && attr.binaryVersion >= 80);
                }
            }
            if (restore) (void) cudaSetDevice(prev);
        }
    }
    (void) cudaGetLastError();
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

}  // namespace

bool poly_moe_hybrid_tc_enabled() noexcept {
    const int ov = g_hybrid_tc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_HYBRID_TC"))
        return v[0] == '1' && v[1] == '\0';
#if !defined(STRATA_HIP_GFX906)
    return STRATA_CUDA_TIER_BOOL("cuda_moe_hybrid_tc");
#else
    return false;
#endif
}

void poly_moe_hybrid_tc_set(int mode) noexcept {
    g_hybrid_tc_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_hybrid_tc_prepare(int max_rr, int n_ff, void* stream) noexcept {
    if (!poly_moe_hybrid_tc_enabled()) return;
    if (max_rr < 1 || n_ff <= 0 || n_ff > 4096 || (n_ff % 32) != 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return;
    }
    if (!device_sm80_ok(dev)) return;
    const cudaStream_t s = cs(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    const int rr = std::min(max_rr, kPolyMoeMaxGroupSlots);
    const size_t hq_need = static_cast<size_t>(rr) * static_cast<size_t>(n_ff / 32) * sizeof(TcQ81Block);
    (void) ensure_state(dev, s, hq_need);
}

void poly_moe_hybrid_tc_release(void* stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return;
    }
    const cudaStream_t key_stream = cs(stream);
    MoeHybridTcState removed{};
    bool found = false;
    try {
        std::lock_guard<std::mutex> lk(g_state_mu);
        auto& slots = g_dev_tables[dev].slots;
        for (auto it = slots.begin(); it != slots.end(); ++it) {
            if (it->key_stream == key_stream) {
                removed = std::move(*it);
                slots.erase(it);
                found = true;
                break;
            }
        }
    } catch (...) {
        return;
    }
    if (!found) return;
    // Synchronize outside g_state_mu so other devices/streams are never blocked.
    (void) cudaStreamSynchronize(key_stream);
    if (removed.s_cold) (void) cudaStreamSynchronize(removed.s_cold);
    for (void* p : removed.retired_hq) {
        if (p) (void) cudaFree(p);
    }
    if (removed.d_hq_cold) (void) cudaFree(removed.d_hq_cold);
    if (removed.d_grp_cold) (void) cudaFree(removed.d_grp_cold);
    if (removed.ev_join) (void) cudaEventDestroy(removed.ev_join);
    if (removed.ev_grp) (void) cudaEventDestroy(removed.ev_grp);
    if (removed.s_cold) (void) cudaStreamDestroy(removed.s_cold);
    (void) cudaGetLastError();
}

namespace detail {

bool poly_moe_hybrid_tc_run(int gu_type, int d_type, const PolyMoeFusedArgs& a, void* stream) {
    if (!poly_moe_hybrid_tc_enabled()) return false;
    if (!tc_fmt_ok(gu_type) || !tc_fmt_ok(d_type)) return false;
    if (a.grp_ready || !a.grp_buf || a.grp_bytes < kPolyMoeGroupBytes) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out) return false;
    if (a.n_tok <= 32 || a.n_used < 1) return false;
    const int rr = a.n_tok * a.n_used;
    if (rr < 33 || rr > kPolyMoeMaxGroupSlots) return false;
    if (a.n_embd <= 0 || a.n_embd > 4096 || (a.n_embd % 16) != 0 || (a.n_embd % tc_fmt_qk(gu_type)) != 0) return false;
    if (a.n_ff <= 0 || a.n_ff > 4096 || (a.n_ff % 32) != 0 || (a.n_ff % tc_fmt_qk(d_type)) != 0) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    if (!device_sm80_ok(dev)) return false;

    const cudaStream_t s = cs(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool capturing = (cap_st != cudaStreamCaptureStatusNone);

    const size_t hq_need = static_cast<size_t>(rr) * static_cast<size_t>(a.n_ff / 32) * sizeof(TcQ81Block);
    MoeHybridTcSnapshot snap{};
    if (!try_get_state(dev, s, hq_need, snap)) {
        if (capturing) return false;  // Never allocate or touch another stream's state inside CUDA Graph capture.
        if (!ensure_state(dev, s, hq_need, &snap)) return false;
    }

    const size_t gu_row = tc_row_bytes(gu_type, a.n_embd);
    const size_t d_row = tc_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;

    PolyMoeGroups* hot_grp = static_cast<PolyMoeGroups*>(a.grp_buf);
    PolyMoeGroups* cold_grp = static_cast<PolyMoeGroups*>(snap.d_grp_cold);

    constexpr int kHotMin = 8;
    constexpr int kTileCn = 32;
    const int gy_hot = std::max(1, rr / kHotMin);

    // 1. Parallel split grouper on caller's stream -> hot_grp (a.grp_buf) + cold_grp (snap.d_grp_cold).
    launch_pdl(poly_moe_split_group_kernel<kHotMin, kTileCn>, dim3(1), dim3(512), 0, s,
               a.ids, rr, a.n_used, hot_grp, cold_grp);
    check_launch("poly_moe_split_group_kernel<8,32>");

    // 2. Fork s_cold after split grouper completes (captures cleanly into a single CUDA Graph DAG).
    struct ColdJoinGuard {
        cudaStream_t main_s;
        cudaStream_t cold_s;
        cudaEvent_t ev;
        bool active = false;
        ~ColdJoinGuard() {
            if (active) {
                (void) cudaEventRecord(ev, cold_s);
                (void) cudaStreamWaitEvent(main_s, ev, 0);
            }
        }
    } join_guard{s, snap.s_cold, snap.ev_join, false};

    check_cuda(cudaEventRecord(snap.ev_grp, s), "poly_moe_hybrid_tc ev_grp record");
    check_cuda(cudaStreamWaitEvent(snap.s_cold, snap.ev_grp, 0), "poly_moe_hybrid_tc s_cold wait");
    join_guard.active = true;

    // 3. Cold bucket (0 < cnt < 8) runs concurrently on s_cold using disjoint cold_grp & d_hq_cold.
    PolyMoeFusedArgs ac = a;
    ac.hq = snap.d_hq_cold;
    ac.grp_buf = snap.d_grp_cold;
    ac.grp_bytes = kPolyMoeGroupBytes;
    ac.grp_ready = true;
    const bool cold_ok = detail::poly_moe_fused_run_cold(gu_type, d_type, ac, 8, rr, snap.s_cold);
    check_cuda(cudaEventRecord(snap.ev_join, snap.s_cold), "poly_moe_hybrid_tc ev_join record");

    // 4. Hot bucket (cnt >= 8, TILE_CN=32) runs on caller's stream `s` using SM80+ INT8 TC kernels.
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(gy_hot));
    const dim3 grid_dn(static_cast<unsigned>(a.n_embd / 16), static_cast<unsigned>(gy_hot));
    const TcQ81Block* xq_tc = static_cast<const TcQ81Block*>(a.xq);
    TcQ81Block* hq_tc = static_cast<TcQ81Block*>(a.hq);
    launch_tc_gu<kTileCn>(gu_type, grid_gu, s, a.table, hot_grp, up_off, gu_row, xq_tc, hq_tc,
                          a.gate_scale, a.up_scale, a.clamp_limit, a.n_embd, a.n_ff);
    launch_tc_down<kTileCn>(d_type, grid_dn, s, a.table, hot_grp, a.down_off, d_row, hq_tc, a.out,
                            a.n_embd, a.n_ff);

    // 5. Rejoin s_cold back into caller's stream `s`.
    check_cuda(cudaStreamWaitEvent(s, snap.ev_join, 0), "poly_moe_hybrid_tc s wait ev_join");
    join_guard.active = false;
    if (!cold_ok) throw std::runtime_error("poly_moe_fused_run_cold failed inside hybrid TC");
    return true;
}

}  // namespace detail

}  // namespace strata::poly

#else  // HIP / Metal / SYCL / STRATA_POLY_NO_SM80_CUDA

namespace strata::poly {

bool poly_moe_hybrid_tc_enabled() noexcept { return false; }
void poly_moe_hybrid_tc_set(int) noexcept {}
void poly_moe_hybrid_tc_prepare(int, int, void*) noexcept {}
#if defined(STRATA_POLY_NO_SM80_CUDA)
void poly_moe_hybrid_tc_release(void*) noexcept {}
#endif

namespace detail {
bool poly_moe_hybrid_tc_run(int, int, const PolyMoeFusedArgs&, void*) { return false; }
}  // namespace detail

}  // namespace strata::poly

#endif
