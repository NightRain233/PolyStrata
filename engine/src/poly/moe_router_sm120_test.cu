// src/poly/moe_router_sm120_test.cu - Standalone GPU unit test for moe_router_sm120.cuh:
//   - R=1..8 parity vs exact BF16 vec8 wide GEMV + route_kernel<8> + poly_moe_group_par_tiled_kernel<4>
//   - Hostile logits (KParts=1 and KParts=kSK): partial/all -INFINITY, +INFINITY, NaN, +INF+(-INF),
//     -0.0f vs +0.0f, exact ties (lowest ID wins), exact pairwise split-K sum, scratch zero-reset
//   - Guard checks: misaligned ptrs, bad shapes, bad layer index, AUTOTUNE=0 rollback, capture-time fail-closed
//   - 50x CUDA Graph replay with alternating R and mutated x; checks done[il]==0, y1_acc==0, y2_acc==0
//   - 50x bitwise-determinism regression (direct + CUDA Graph replay) for R=1 and R=8 with PolyMoeGroups
//   - Multi-owner isolation + release()
// Exit 77 when not running on an eligible sm_89/sm_120/sm_121 tier.
#define STRATA_POLY_MOE_ROUTER_SM120_IMPL 1
#include "cuda_hw_topo.hpp"
#include "moe_router_sm120.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CK(call) do {                                                                    \
    cudaError_t _e = (call);                                                             \
    if (_e != cudaSuccess) {                                                             \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                     cudaGetErrorString(_e));                                            \
        std::exit(2);                                                                    \
    }                                                                                    \
} while (0)

#define EXPECT(cond, msg) do {                                                           \
    if (!(cond)) {                                                                       \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
        ++g_failures;                                                                    \
    }                                                                                    \
} while (0)

namespace {

int g_failures = 0;

constexpr int kNin = 2048;
constexpr int kNout1 = 256;
constexpr int kNused = 8;
constexpr int kMaxR = 8;
constexpr int kSK = strata::poly::moe_router_sm120_detail::kSK;
constexpr int kLayers = 4;

__device__ __forceinline__ float ref_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int WIDTH>
__device__ __forceinline__ uint32_t ref_warp_scan_inc(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

__global__ void __launch_bounds__(256)
ref_gemv_bf16_wide(const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                   const float* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                   int rows) {
    __shared__ float part[8][kMaxR];
    const bool second = int(blockIdx.x) >= kNout1;
    const int o = second ? int(blockIdx.x) - kNout1 : int(blockIdx.x);
    const int n_out = second ? 1 : kNout1;
    const int tid = int(threadIdx.x);
    const uint4 raw = reinterpret_cast<const uint4*>((second ? w2 : w1) + size_t(o) * kNin)[tid];
    const float w0 = __uint_as_float(raw.x << 16), w1v = __uint_as_float(raw.x & 0xffff0000u);
    const float w2v = __uint_as_float(raw.y << 16), w3 = __uint_as_float(raw.y & 0xffff0000u);
    const float w4 = __uint_as_float(raw.z << 16), w5 = __uint_as_float(raw.z & 0xffff0000u);
    const float w6 = __uint_as_float(raw.w << 16), w7 = __uint_as_float(raw.w & 0xffff0000u);
    const int warp = tid >> 5, lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x) + (tid << 1);
    for (int t = 0; t < rows; ++t) {
        const float4* xr = x4 + size_t(t) * (kNin >> 2);
        const float4 a = __ldg(xr), b = __ldg(xr + 1);
        float acc = fmaf(w0, a.x, fmaf(w1v, a.y, fmaf(w2v, a.z, fmaf(w3, a.w,
                    fmaf(w4, b.x, fmaf(w5, b.y, fmaf(w6, b.z, w7 * b.w)))))));
        acc = ref_warp_sum(acc);
        if (lane == 0) part[warp][t] = acc;
    }
    __syncthreads();
    if (tid < rows) {
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) s += part[k][tid];
        (second ? y2 : y1)[size_t(tid) * n_out + o] = s;
    }
}

__global__ void ref_route_kernel(const float* __restrict__ logits, int rows,
                                 int32_t* __restrict__ ids, float* __restrict__ w) {
    constexpr int PER = 8;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* lg = logits + size_t(row) * kNout1;
    float p[PER], pick[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; ++k) { p[k] = lg[lane + k * 32]; mx = fmaxf(mx, p[k]); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float se = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) { p[k] = expf(p[k] - mx); se += p[k]; }
    const float inv = 1.0f / ref_warp_sum(se);
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        p[k] *= inv;
        pick[k] = p[k];
        if (!(pick[k] > -INFINITY)) { pick[k] = -FLT_MAX; p[k] = 0.0f; }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < kNused; ++j) {
        float best = -INFINITY;
        int at = kNout1;
#pragma unroll
        for (int k = 0; k < PER; ++k) if (pick[k] > best) { best = pick[k]; at = lane + k * 32; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffffu, best, o);
            const int a = __shfl_xor_sync(0xffffffffu, at, o);
            if (b > best || (b == best && a < at)) { best = b; at = a; }
        }
        if (at >= kNout1) at = j;
        float pw = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) if (lane + k * 32 == at) { pw = p[k]; pick[k] = -INFINITY; }
        pw = __shfl_sync(0xffffffffu, pw, at & 31);
        if (!isfinite(pw)) pw = 0.0f;
        sum += pw;
        if (lane == j) { mine = pw; my_id = at; }
    }
    if (lane >= kNused) return;
    ids[size_t(row) * kNused + lane] = my_id;
    w[size_t(row) * kNused + lane] = mine / fmaxf(sum, 6.103515625e-5f);
}

__global__ void __launch_bounds__(512)
ref_group_par_tiled4(const int32_t* ids, int count, strata::poly::PolyMoeGroups* out) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint16_t s_base[512];
    __shared__ uint16_t s_w_he[16], s_w_ht[16], s_w_ce[16], s_w_ct[16];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    s_cnt[tid] = 0u;
    __syncthreads();
    int32_t my_e = -1;
    uint32_t my_off = 0u;
    if (tid < count) { my_e = ids[tid]; my_off = atomicAdd(&s_cnt[my_e], 1u); }
    __syncthreads();
    const uint32_t c = s_cnt[tid], nt = (c + 3u) >> 2;
    const bool ih = (c >= 4u), ic = (c > 0u && c < 4u);
    const uint32_t ihe = ref_warp_scan_inc<32>(ih ? c : 0u, lane);
    const uint32_t iht = ref_warp_scan_inc<32>(ih ? nt : 0u, lane);
    const uint32_t ice = ref_warp_scan_inc<32>(ic ? c : 0u, lane);
    const uint32_t ict = ref_warp_scan_inc<32>(ic ? 1u : 0u, lane);
    if (lane == 31) {
        s_w_he[warp] = uint16_t(ihe); s_w_ht[warp] = uint16_t(iht);
        s_w_ce[warp] = uint16_t(ice); s_w_ct[warp] = uint16_t(ict);
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t phe = ref_warp_scan_inc<16>(lane < 16 ? uint32_t(s_w_he[lane]) : 0u, lane);
        const uint32_t pht = ref_warp_scan_inc<16>(lane < 16 ? uint32_t(s_w_ht[lane]) : 0u, lane);
        const uint32_t pce = ref_warp_scan_inc<16>(lane < 16 ? uint32_t(s_w_ce[lane]) : 0u, lane);
        const uint32_t pct = ref_warp_scan_inc<16>(lane < 16 ? uint32_t(s_w_ct[lane]) : 0u, lane);
        if (lane < 16) {
            s_w_he[lane] = uint16_t(phe); s_w_ht[lane] = uint16_t(pht);
            s_w_ce[lane] = uint16_t(pce); s_w_ct[lane] = uint16_t(pct);
        }
    }
    __syncthreads();
    const uint32_t the = uint32_t(s_w_he[15]), tht = uint32_t(s_w_ht[15]);
    if (ih) {
        const uint32_t be = (warp > 0 ? uint32_t(s_w_he[warp - 1]) : 0u) + (ihe - c);
        const uint32_t bt = (warp > 0 ? uint32_t(s_w_ht[warp - 1]) : 0u) + (iht - nt);
        s_base[tid] = uint16_t(be);
        for (uint32_t k = 0; k < nt; ++k) {
            out->grp_expert[bt + k] = tid;
            out->grp_start[bt + k] = uint16_t(be + k * 4u);
        }
    } else if (ic) {
        const uint32_t be = (warp > 0 ? uint32_t(s_w_ce[warp - 1]) : 0u) + (ice - c);
        const uint32_t bt = (warp > 0 ? uint32_t(s_w_ct[warp - 1]) : 0u) + (ict - 1u);
        s_base[tid] = uint16_t(the + be);
        out->grp_expert[tht + bt] = tid;
        out->grp_start[tht + bt] = uint16_t(the + be);
    }
    if (tid == 511) {
        const uint32_t tt = tht + uint32_t(s_w_ct[15]);
        out->grp_start[tt] = uint16_t(count);
        out->n_groups = int32_t(tt);
    }
    __syncthreads();
    if (tid < count) {
        const uint32_t pos = uint32_t(s_base[my_e]) + my_off;
        out->ent_slot[pos] = uint16_t(tid);
        out->ent_tok[pos] = uint16_t(tid / kNused);
    }
}

template <int KParts>
__global__ void test_hostile_redux_kernel(float* y1_acc, float* y2_acc, float* rl, float* sg,
                                          int32_t* ids, float* wts, strata::poly::PolyMoeGroups* grp, int rows) {
    strata::poly::moe_router_sm120_detail::dev_redux_route_group_256<KParts>(
        y1_acc, y2_acc, rl, sg, rows, ids, wts, grp);
}

float host_pairwise_sum_16(const float v[16]) {
    const float s0 = (v[0] + v[1]) + (v[2] + v[3]);
    const float s1 = (v[4] + v[5]) + (v[6] + v[7]);
    const float s2 = (v[8] + v[9]) + (v[10] + v[11]);
    const float s3 = (v[12] + v[13]) + (v[14] + v[15]);
    return (s0 + s1) + (s2 + s3);
}

bool groups_bit_exact(const strata::poly::PolyMoeGroups& a, const strata::poly::PolyMoeGroups& b, int count) {
    if (a.n_groups != b.n_groups) return false;
    if (a.n_groups < 0 || a.n_groups > strata::poly::kPolyMoeMaxGroupSlots) return false;
    if (a.grp_start[a.n_groups] != count) return false;
    if (std::memcmp(a.grp_expert, b.grp_expert, size_t(a.n_groups) * sizeof(int32_t)) != 0) return false;
    if (std::memcmp(a.grp_start, b.grp_start, size_t(a.n_groups + 1) * sizeof(uint16_t)) != 0) return false;
    if (std::memcmp(a.ent_slot, b.ent_slot, size_t(count) * sizeof(uint16_t)) != 0) return false;
    if (std::memcmp(a.ent_tok, b.ent_tok, size_t(count) * sizeof(uint16_t)) != 0) return false;
    return true;
}

bool groups_slots_sorted(const strata::poly::PolyMoeGroups& g, int count) {
    if (g.n_groups < 0 || g.n_groups > strata::poly::kPolyMoeMaxGroupSlots) return false;
    if (g.grp_start[g.n_groups] != count) return false;
    int prev_ex = -1;
    int prev_slot = -1;
    for (int gi = 0; gi < g.n_groups; ++gi) {
        const int s = g.grp_start[gi], e = g.grp_start[gi + 1];
        const int ex = g.grp_expert[gi];
        if (ex < 0 || ex >= kNout1 || s < 0 || e < s || e > count) return false;
        if (ex != prev_ex) {
            prev_ex = ex;
            prev_slot = -1;
        }
        for (int i = s; i < e; ++i) {
            if (int(g.ent_slot[i]) <= prev_slot) return false;
            if (g.ent_tok[i] != g.ent_slot[i] / kNused) return false;
            prev_slot = int(g.ent_slot[i]);
        }
    }
    return true;
}

bool groups_equiv(const strata::poly::PolyMoeGroups& a, const strata::poly::PolyMoeGroups& b, int count) {
    if (a.n_groups != b.n_groups) return false;
    for (int g = 0; g < a.n_groups; ++g) {
        if (a.grp_expert[g] != b.grp_expert[g] || a.grp_start[g] != b.grp_start[g]) return false;
    }
    if (a.grp_start[a.n_groups] != count) return false;
    // atomicAdd assigns an expert's slots across its ceil(c/4) tiles in arbitrary order; compare per-expert unions.
    std::vector<std::vector<uint32_t>> ea(256), eb(256);
    for (int g = 0; g < a.n_groups; ++g) {
        const int s = a.grp_start[g], e = a.grp_start[g + 1];
        const int ex = a.grp_expert[g];
        if (ex < 0 || ex >= 256 || s < 0 || e < s || e > count) return false;
        for (int i = s; i < e; ++i) {
            if (a.ent_tok[i] != a.ent_slot[i] / kNused) return false;
            ea[ex].push_back((uint32_t(a.ent_slot[i]) << 16) | a.ent_tok[i]);
            eb[ex].push_back((uint32_t(b.ent_slot[i]) << 16) | b.ent_tok[i]);
        }
    }
    for (int ex = 0; ex < 256; ++ex) {
        std::sort(ea[ex].begin(), ea[ex].end());
        std::sort(eb[ex].begin(), eb[ex].end());
        if (ea[ex] != eb[ex]) return false;
    }
    return true;
}

void verify_scratch_zeroed(const void* owner) {
    const float *y1 = nullptr, *y2 = nullptr;
    const uint32_t* dn = nullptr;
    int nl = 0;
    strata::poly::cuda_sm120_moe_router_debug_scratch_for_test(owner, &y1, &y2, &dn, &nl);
    EXPECT(y1 != nullptr && y2 != nullptr && dn != nullptr && nl >= kLayers, "scratch allocated");
    if (!y1 || !y2 || !dn || nl <= 0) return;
    std::vector<uint32_t> hdn(nl);
    std::vector<float> hy1(size_t(nl) * kSK * kMaxR * kNout1), hy2(size_t(nl) * kSK * kMaxR);
    CK(cudaMemcpy(hdn.data(), dn, hdn.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy1.data(), y1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy2.data(), y2, hy2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int bad_dn = 0, bad_y1 = 0, bad_y2 = 0;
    for (uint32_t v : hdn) if (v != 0u) ++bad_dn;
    for (float v : hy1) { uint32_t u; std::memcpy(&u, &v, 4); if (u != 0u) ++bad_y1; }
    for (float v : hy2) { uint32_t u; std::memcpy(&u, &v, 4); if (u != 0u) ++bad_y2; }
    EXPECT(bad_dn == 0 && bad_y1 == 0 && bad_y2 == 0, "done/y1_acc/y2_acc all exact zero after replay");
}

}  // namespace

int main() {
    namespace sp = strata::poly;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return 77;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    const auto topo = sp::cuda_detail::cuda_hw_topo(dev);
    sp::cuda_detail::CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.split = false;
    sp::cuda_detail::CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;
    const bool res_ok =
        sp::cuda_detail::is_cuda_sm120_96g_linux_tier(topo, ctx_res) ||
        sp::cuda_detail::is_cuda_sm121_gb10_128g_uma_tier(topo, ctx_res);
    const bool part_ok =
        sp::cuda_detail::is_cuda_sm89_24g_linux_partial_tier(topo, ctx_part) ||
        sp::cuda_detail::is_cuda_sm89_16g_wddm_tier(topo, ctx_part) ||
        sp::cuda_detail::is_cuda_sm120_8g_wddm_tier(topo, ctx_part);
    if (!res_ok && !part_ok) {
        std::printf("[SKIP] moe_router_sm120_test: unsupported CUDA tier\n");
        return 77;
    }
    const bool use_all_cached = res_ok;

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::mt19937 rng(20270109u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<uint16_t> hw1(size_t(kNout1) * kNin), hw2(kNin);
    for (auto& v : hw1) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }
    for (auto& v : hw2) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }

    uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
    float *d_x = nullptr, *d_rl = nullptr, *d_sg = nullptr, *d_wts = nullptr;
    float *d_rl_ref = nullptr, *d_sg_ref = nullptr, *d_wts_ref = nullptr;
    int32_t *d_ids = nullptr, *d_ids_ref = nullptr;
    sp::PolyMoeGroups *d_grp = nullptr, *d_grp_ref = nullptr;

    CK(cudaMalloc(&d_w1, hw1.size() * sizeof(uint16_t) + 32));
    CK(cudaMalloc(&d_w2, hw2.size() * sizeof(uint16_t) + 32));
    CK(cudaMalloc(&d_x, size_t(kMaxR) * kNin * sizeof(float) + 32));
    CK(cudaMalloc(&d_rl, size_t(kMaxR) * kNout1 * sizeof(float)));
    CK(cudaMalloc(&d_sg, size_t(kMaxR) * sizeof(float)));
    CK(cudaMalloc(&d_ids, size_t(kMaxR) * kNused * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, size_t(kMaxR) * kNused * sizeof(float)));
    CK(cudaMalloc(&d_grp, sizeof(sp::PolyMoeGroups)));
    CK(cudaMalloc(&d_rl_ref, size_t(kMaxR) * kNout1 * sizeof(float)));
    CK(cudaMalloc(&d_sg_ref, size_t(kMaxR) * sizeof(float)));
    CK(cudaMalloc(&d_ids_ref, size_t(kMaxR) * kNused * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts_ref, size_t(kMaxR) * kNused * sizeof(float)));
    CK(cudaMalloc(&d_grp_ref, sizeof(sp::PolyMoeGroups)));
    CK(cudaMemcpy(d_w1, hw1.data(), hw1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2, hw2.data(), hw2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    int owner_a = 0, owner_b = 0, owner_uncap = 0;

    // 1. Guard & rollback checks (zero launches).
    sp::cuda_sm120_moe_router_reset_launch_count_for_test();
    EXPECT(sp::cuda_sm120_moe_router_prepare(&owner_a, kLayers, kNin, kNout1, kNused, use_all_cached, false, st), "prepare A");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(nullptr, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null owner");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, nullptr, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null w1");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, nullptr, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null w2");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, nullptr, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null x");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, nullptr, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null rl");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, nullptr, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null sg");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, nullptr, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "null ids");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, nullptr, d_grp, kNin, kNout1, kNused, 4, st), "null wts");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1 + 1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned w1");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2 + 1, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned w2");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x + 1, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned x");
    auto* rl_mis = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_rl) + 2u);
    auto* sg_mis = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_sg) + 2u);
    auto* ids_mis = reinterpret_cast<int32_t*>(reinterpret_cast<uintptr_t>(d_ids) + 2u);
    auto* wts_mis = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_wts) + 2u);
    auto* grp_mis = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_grp) + 2u);
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, rl_mis, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned rl");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, sg_mis, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned sg");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, ids_mis, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "misaligned ids");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, wts_mis, d_grp, kNin, kNout1, kNused, 4, st), "misaligned wts");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, grp_mis, kNin, kNout1, kNused, 4, st), "misaligned grp_dst");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, 1536, kNout1, kNused, 4, st), "bad n_embd");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, 128, kNused, 4, st), "bad n_expert");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, 4, 4, st), "bad n_used");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 0, st), "rows=0");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 9, st), "rows=9");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, -1, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "il=-1");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, kLayers, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "il=n_layers");
    if (!part_ok) {
        EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, false, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "all_cached=false");
    }
    if (!res_ok) {
        EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, true, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "all_cached=true fails closed on partial-only tier");
    }
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, true, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "split=true");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 1, st), "rows=1 with non-null grp_dst");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_x, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "rl overlaps x");
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_x, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "sg overlaps x");

    sp::cuda_detail::set_cuda_autotune_override_for_test(0);
    EXPECT(!sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "AUTOTUNE=0 rollback");
    sp::cuda_detail::set_cuda_autotune_override_for_test(-1);
    EXPECT(sp::cuda_sm120_moe_router_launch_count_for_test() == 0, "zero launches across all negative guards");

    // 2. Capture-time fail-closed check for unprepared owner (no cudaMalloc inside capture).
    {
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool ok_uncap = sp::cuda_sm120_moe_router_bf16_shgate_route(
            &owner_uncap, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st);
        CK(cudaStreamEndCapture(st, &g));
        if (g) CK(cudaGraphDestroy(g));
        EXPECT(!ok_uncap, "unprepared owner fails closed during capture");
        EXPECT(sp::cuda_sm120_moe_router_launch_count_for_test() == 0, "zero launch on unprepared capture");
    }

    // 3. Parity for R = 1..8 across random inputs (check rl, sg, ids, wts, PolyMoeGroups).
    float worst_rl = 0.0f, worst_sg = 0.0f, worst_w = 0.0f;
    for (int rows = 1; rows <= 8; ++rows) {
        std::vector<float> hx(size_t(rows) * kNin);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_rl, 0xff, size_t(rows) * kNout1 * sizeof(float), st));
        CK(cudaMemsetAsync(d_sg, 0xff, size_t(rows) * sizeof(float), st));
        CK(cudaMemsetAsync(d_ids, 0xff, size_t(rows) * kNused * sizeof(int32_t), st));
        CK(cudaMemsetAsync(d_wts, 0xff, size_t(rows) * kNused * sizeof(float), st));
        CK(cudaMemsetAsync(d_grp, 0xff, sizeof(sp::PolyMoeGroups), st));

        ref_gemv_bf16_wide<<<257, 256, 0, st>>>(d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, rows);
        ref_route_kernel<<<rows, 32, 0, st>>>(d_rl_ref, rows, d_ids_ref, d_wts_ref);
        if (rows >= 2) ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, rows * kNused, d_grp_ref);

        const uint64_t before = sp::cuda_sm120_moe_router_launch_count_for_test();
        void* grp_dst = (rows >= 2) ? static_cast<void*>(d_grp) : nullptr;
        const bool launched = sp::cuda_sm120_moe_router_bf16_shgate_route(
            &owner_a, rows % kLayers, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
            grp_dst, kNin, kNout1, kNused, rows, st);
        CK(cudaStreamSynchronize(st));
        EXPECT(launched && sp::cuda_sm120_moe_router_launch_count_for_test() == before + 1, "fast path launched");

        std::vector<float> rl(rows * kNout1), rl_r(rows * kNout1), sg(rows), sg_r(rows), wt(rows * kNused), wt_r(rows * kNused);
        std::vector<int32_t> id(rows * kNused), id_r(rows * kNused);
        CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rl_r.data(), d_rl_ref, rl_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sg_r.data(), d_sg_ref, sg_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));

        float erl = 0.0f, esg = 0.0f, ew = 0.0f;
        int idm = 0;
        for (size_t i = 0; i < rl.size(); ++i) erl = std::max(erl, std::fabs(rl[i] - rl_r[i]));
        for (size_t i = 0; i < sg.size(); ++i) esg = std::max(esg, std::fabs(sg[i] - sg_r[i]));
        for (size_t i = 0; i < id.size(); ++i) if (id[i] != id_r[i]) ++idm;
        for (size_t i = 0; i < wt.size(); ++i) ew = std::max(ew, std::fabs(wt[i] - wt_r[i]));
        worst_rl = std::max(worst_rl, erl);
        worst_sg = std::max(worst_sg, esg);
        worst_w = std::max(worst_w, ew);
        EXPECT(erl <= 5e-5f && esg <= 5e-5f && ew <= 1e-5f && idm == 0, "R parity within 2xTF32 FP32 tolerance");
        if (rows >= 2) {
            sp::PolyMoeGroups ga{}, gb{};
            CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
            EXPECT(groups_equiv(ga, gb, rows * kNused), "PolyMoeGroups exact match");
        }
        verify_scratch_zeroed(&owner_a);

        // Also exercise partial-VRAM grp_dst == nullptr path for rows = 2..8.
        if (rows >= 2) {
            CK(cudaMemsetAsync(d_rl, 0xff, size_t(rows) * kNout1 * sizeof(float), st));
            CK(cudaMemsetAsync(d_sg, 0xff, size_t(rows) * sizeof(float), st));
            CK(cudaMemsetAsync(d_ids, 0xff, size_t(rows) * kNused * sizeof(int32_t), st));
            CK(cudaMemsetAsync(d_wts, 0xff, size_t(rows) * kNused * sizeof(float), st));
            const bool launched_ng = sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, rows % kLayers, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                nullptr, kNin, kNout1, kNused, rows, st);
            CK(cudaStreamSynchronize(st));
            EXPECT(launched_ng, "grp_dst == nullptr launched for rows >= 2");
            CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
            float erl_ng = 0.0f, esg_ng = 0.0f, ew_ng = 0.0f;
            int idm_ng = 0;
            for (size_t i = 0; i < rl.size(); ++i) erl_ng = std::max(erl_ng, std::fabs(rl[i] - rl_r[i]));
            for (size_t i = 0; i < sg.size(); ++i) esg_ng = std::max(esg_ng, std::fabs(sg[i] - sg_r[i]));
            for (size_t i = 0; i < id.size(); ++i) if (id[i] != id_r[i]) ++idm_ng;
            for (size_t i = 0; i < wt.size(); ++i) ew_ng = std::max(ew_ng, std::fabs(wt[i] - wt_r[i]));
            EXPECT(erl_ng <= 5e-5f && esg_ng <= 5e-5f && ew_ng <= 1e-5f && idm_ng == 0,
                   "grp_dst == nullptr parity for rows >= 2");
            verify_scratch_zeroed(&owner_a);
        }
    }

    // 4. Hostile epilogue test (NaN, +INF, all -INF, partial -INF, -FLT_MAX vs -INF, -0.0f vs +0.0f, exact ties,
    //    underflowed expf ties {0, -100, -200} and {0, -200, -INF}) + hot-expert PolyMoeGroups (c >= 4, nt >= 2).
    {
        constexpr int R = 8;
        std::vector<float> hlg(R * kNout1, -1.0f), hsg(R, 0.25f);
        // Row 0: single NaN poisons row -> ids 0..7, w 0
        hlg[0 * kNout1 + 123] = std::numeric_limits<float>::quiet_NaN();
        // Row 1: single +INF poisons row -> ids 0..7, w 0
        hlg[1 * kNout1 + 77] = std::numeric_limits<float>::infinity();
        // Row 2: all -INF -> ids 0..7, w 0
        for (int e = 0; e < kNout1; ++e) hlg[2 * kNout1 + e] = -std::numeric_limits<float>::infinity();
        // Row 3: partial -INF (2 finite: 50 and 10)
        for (int e = 0; e < kNout1; ++e) hlg[3 * kNout1 + e] = -std::numeric_limits<float>::infinity();
        hlg[3 * kNout1 + 10] = 1.0f;
        hlg[3 * kNout1 + 50] = 2.0f;
        // Row 4: -FLT_MAX vs -INF (finite -FLT_MAX beats -INF)
        for (int e = 0; e < kNout1; ++e) hlg[4 * kNout1 + e] = -std::numeric_limits<float>::infinity();
        hlg[4 * kNout1 + 200] = -FLT_MAX;
        // Row 5: -0.0f vs +0.0f exact tie (lower ID wins even if -0.0f!)
        for (int e = 0; e < kNout1; ++e) hlg[5 * kNout1 + e] = -5.0f;
        hlg[5 * kNout1 + 3] = -0.0f;
        hlg[5 * kNout1 + 7] = +0.0f;
        hlg[5 * kNout1 + 9] = -0.0f;
        // Row 6: {0.0f, -100.0f, -200.0f} -> expf underflows to 0.0f, so ID 5 (-200) must beat ID 10 (-100)
        for (int e = 0; e < kNout1; ++e) hlg[6 * kNout1 + e] = -300.0f;
        hlg[6 * kNout1 + 5] = -200.0f;
        hlg[6 * kNout1 + 10] = -100.0f;
        hlg[6 * kNout1 + 20] = 0.0f;
        // Row 7: {0.0f, -200.0f, -INFINITY} -> expf underflows to 0.0f, so ID 5 (-INF) must beat ID 10 (-200)
        for (int e = 0; e < kNout1; ++e) hlg[7 * kNout1 + e] = -300.0f;
        hlg[7 * kNout1 + 5] = -std::numeric_limits<float>::infinity();
        hlg[7 * kNout1 + 10] = -200.0f;
        hlg[7 * kNout1 + 20] = 0.0f;

        float *hy1 = nullptr, *hy2 = nullptr;
        CK(cudaMalloc(&hy1, hlg.size() * sizeof(float)));
        CK(cudaMalloc(&hy2, hsg.size() * sizeof(float)));
        CK(cudaMemcpyAsync(hy1, hlg.data(), hlg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(hy2, hsg.data(), hsg.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        ref_route_kernel<<<R, 32, 0, st>>>(hy1, R, d_ids_ref, d_wts_ref);
        ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, R * kNused, d_grp_ref);
        test_hostile_redux_kernel<1><<<1, 256, 0, st>>>(hy1, hy2, d_rl, d_sg, d_ids, d_wts, d_grp, R);
        CK(cudaStreamSynchronize(st));

        std::vector<int32_t> id(R * kNused), id_r(R * kNused);
        std::vector<float> wt(R * kNused), wt_r(R * kNused);
        sp::PolyMoeGroups ga{}, gb{};
        CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
        int hm = 0;
        float hwe = 0.0f;
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < kNused; ++k) {
                const int i = r * kNused + k;
                if (id[i] != id_r[i]) {
                    std::fprintf(stderr, "hostile row %d slot %d: got id=%d ref=%d (w=%.6f vs %.6f)\n",
                                 r, k, id[i], id_r[i], wt[i], wt_r[i]);
                    ++hm;
                }
                hwe = std::max(hwe, std::fabs(wt[i] - wt_r[i]));
            }
        }
        EXPECT(hm == 0 && hwe <= 1e-6f, "hostile NaN/+INF/-INF/-FLT_MAX/-0/+0/underflow-expf ties exact parity");
        // Note: expf(-100.0f) is a non-zero FP32 subnormal (~3.72e-44) when FTZ is off, so ID 10 beats ID 0..5 on row 6
        // (and hm == 0 above already asserts exact match with ref_route_kernel). Check true underflow with -105 below.
        EXPECT(id[7 * kNused + 0] == 20 && id[7 * kNused + 1] == 0 && id[7 * kNused + 2] == 1 && id[7 * kNused + 5] == 4 && id[7 * kNused + 6] == 5,
               "row 7 {0,-200,-INF} picks ID 5 before ID 10");
        EXPECT(groups_equiv(ga, gb, R * kNused), "hot-expert PolyMoeGroups exact match (c >= 4, nt >= 2)");
        EXPECT(groups_slots_sorted(ga, R * kNused), "hostile KParts=1 PolyMoeGroups ent_slot strictly ascending");
        bool saw_hot_split = false;
        for (int g = 0; g + 1 < ga.n_groups; ++g) {
            if (ga.grp_expert[g] == ga.grp_expert[g + 1]) saw_hot_split = true;
        }
        EXPECT(saw_hot_split, "hostile test exercised hot-expert multi-tile split (nt >= 2)");

        // True expf underflow tie: {0.0f, -105.0f, -200.0f} (expf(-105.0f) == 0.0f in FP32) -> ID 5 beats ID 10.
        {
            std::vector<float> hu(kNout1, -300.0f);
            hu[5] = -200.0f;
            hu[10] = -105.0f;
            hu[20] = 0.0f;
            CK(cudaMemcpyAsync(hy1, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(hy2, hsg.data(), sizeof(float), cudaMemcpyHostToDevice, st));
            ref_route_kernel<<<1, 32, 0, st>>>(hy1, 1, d_ids_ref, d_wts_ref);
            test_hostile_redux_kernel<1><<<1, 256, 0, st>>>(hy1, hy2, d_rl, d_sg, d_ids, d_wts, nullptr, 1);
            CK(cudaStreamSynchronize(st));
            std::vector<int32_t> uid(kNused), uid_r(kNused);
            CK(cudaMemcpy(uid.data(), d_ids, uid.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(uid_r.data(), d_ids_ref, uid_r.size() * 4, cudaMemcpyDeviceToHost));
            EXPECT(uid == uid_r && uid[0] == 20 && uid[6] == 5,
                   "{0,-105,-200} true expf underflow picks ID 5 before ID 10 and matches ref");
        }

        // Degenerate all-NaN/INF R=7 rows -> every expert 0..7 has c=7, nt=2.
        {
            constexpr int RD = 7;
            std::vector<float> hdeg(RD * kNout1, -std::numeric_limits<float>::infinity());
            CK(cudaMemcpyAsync(hy1, hdeg.data(), hdeg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(hy2, hsg.data(), RD * sizeof(float), cudaMemcpyHostToDevice, st));
            ref_route_kernel<<<RD, 32, 0, st>>>(hy1, RD, d_ids_ref, d_wts_ref);
            ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, RD * kNused, d_grp_ref);
            test_hostile_redux_kernel<1><<<1, 256, 0, st>>>(hy1, hy2, d_rl, d_sg, d_ids, d_wts, d_grp, RD);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
            EXPECT(groups_equiv(ga, gb, RD * kNused) && ga.n_groups == 16 && groups_slots_sorted(ga, RD * kNused),
                   "degenerate R=7 (c=7, nt=2 on 8 experts => 16 groups) exact match + ascending slots");
        }
        CK(cudaFree(hy1));
        CK(cudaFree(hy2));
    }

    // 4a. Hostile split-K epilogue test (KParts = kSK): inject NaN, +INF, -INF, +INF+(-INF), -0.0f into
    //     non-zero sk lanes (sk=7, sk=15) and verify bit-exact pairwise tree sum + scratch self-reset.
    {
        constexpr int R = 8;
        std::vector<float> hy1_sk(size_t(kSK) * kMaxR * kNout1, 0.0f);
        std::vector<float> hy2_sk(size_t(kSK) * kMaxR, 0.0f);
        auto y1_at = [&](int sk, int r, int e) -> float& {
            return hy1_sk[(size_t(sk) * kMaxR + r) * kNout1 + e];
        };
        auto y2_at = [&](int sk, int r) -> float& {
            return hy2_sk[size_t(sk) * kMaxR + r];
        };

        // Row 0: finite baseline across sk=0..15 + NaN injected in sk=7 at expert 123 -> degenerate [0..7], wts=0
        for (int e = 0; e < kNout1; ++e) y1_at(0, 0, e) = -1.0f;
        y1_at(7, 0, 123) = std::numeric_limits<float>::quiet_NaN();
        // Row 1: finite baseline + +INF injected in sk=15 at expert 77 -> degenerate [0..7], wts=0
        for (int e = 0; e < kNout1; ++e) y1_at(0, 1, e) = -1.0f;
        y1_at(15, 1, 77) = std::numeric_limits<float>::infinity();
        // Row 2: +INF in sk=7 and -INF in sk=15 at expert 42 (+INF + -INF = NaN) -> degenerate [0..7], wts=0
        for (int e = 0; e < kNout1; ++e) y1_at(0, 2, e) = -1.0f;
        y1_at(7, 2, 42) = std::numeric_limits<float>::infinity();
        y1_at(15, 2, 42) = -std::numeric_limits<float>::infinity();
        // Row 3: all -INF injected via sk=15 (with finite values in sk=0) -> degenerate [0..7], wts=0
        for (int e = 0; e < kNout1; ++e) {
            y1_at(0, 3, e) = 0.5f;
            y1_at(15, 3, e) = -std::numeric_limits<float>::infinity();
        }
        // Row 4: partial -INF in sk=7, only experts 10 (+1.0 split) and 50 (+2.0 split) finite
        for (int e = 0; e < kNout1; ++e) y1_at(7, 4, e) = -std::numeric_limits<float>::infinity();
        y1_at(7, 4, 10) = 0.0f;
        y1_at(0, 4, 10) = 0.25f;
        y1_at(15, 4, 10) = 0.75f;
        y1_at(7, 4, 50) = 0.0f;
        y1_at(3, 4, 50) = 1.25f;
        y1_at(11, 4, 50) = 0.75f;
        // Row 5: -0.0f vs +0.0f split across sk lanes (all 16 lanes -0.0f -> -0.0f; single -0.0f + 0.0f -> +0.0f)
        for (int e = 0; e < kNout1; ++e) y1_at(0, 5, e) = -5.0f;
        for (int sk = 0; sk < kSK; ++sk) {
            y1_at(sk, 5, 3) = -0.0f;
            y1_at(sk, 5, 7) = (sk == 7) ? -0.0f : +0.0f;
            y1_at(sk, 5, 9) = -0.0f;
        }
        // Rows 6 & 7: non-trivial split floats across all 16 sk lanes for exact pairwise sum check
        for (int r = 6; r < 8; ++r) {
            for (int e = 0; e < kNout1; ++e) {
                for (int sk = 0; sk < kSK; ++sk) y1_at(sk, r, e) = nd(rng);
            }
        }
        // y2_acc: non-trivial values across all 16 sk lanes + hostile values in non-zero sk lanes
        for (int r = 0; r < R; ++r) {
            for (int sk = 0; sk < kSK; ++sk) y2_at(sk, r) = nd(rng);
        }
        y2_at(7, 0) = std::numeric_limits<float>::quiet_NaN();
        y2_at(15, 1) = std::numeric_limits<float>::infinity();
        y2_at(7, 2) = -std::numeric_limits<float>::infinity();
        for (int sk = 0; sk < kSK; ++sk) y2_at(sk, 3) = -0.0f;

        // Compute exact host balanced pairwise tree reference.
        std::vector<float> hlg_ref(size_t(R) * kNout1), hsg_ref(R);
        for (int r = 0; r < R; ++r) {
            float v2[kSK];
            for (int sk = 0; sk < kSK; ++sk) v2[sk] = y2_at(sk, r);
            hsg_ref[r] = host_pairwise_sum_16(v2);
            for (int e = 0; e < kNout1; ++e) {
                float v1[kSK];
                for (int sk = 0; sk < kSK; ++sk) v1[sk] = y1_at(sk, r, e);
                hlg_ref[size_t(r) * kNout1 + e] = host_pairwise_sum_16(v1);
            }
        }

        float *dy1_sk = nullptr, *dy2_sk = nullptr, *dlg_ref = nullptr;
        CK(cudaMalloc(&dy1_sk, hy1_sk.size() * sizeof(float)));
        CK(cudaMalloc(&dy2_sk, hy2_sk.size() * sizeof(float)));
        CK(cudaMalloc(&dlg_ref, hlg_ref.size() * sizeof(float)));
        CK(cudaMemcpyAsync(dy1_sk, hy1_sk.data(), hy1_sk.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dy2_sk, hy2_sk.data(), hy2_sk.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dlg_ref, hlg_ref.data(), hlg_ref.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        ref_route_kernel<<<R, 32, 0, st>>>(dlg_ref, R, d_ids_ref, d_wts_ref);
        ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, R * kNused, d_grp_ref);
        test_hostile_redux_kernel<kSK><<<1, 256, 0, st>>>(dy1_sk, dy2_sk, d_rl, d_sg, d_ids, d_wts, d_grp, R);
        CK(cudaStreamSynchronize(st));

        std::vector<float> rl(R * kNout1), sg(R), wt(R * kNused), wt_r(R * kNused);
        std::vector<int32_t> id(R * kNused), id_r(R * kNused);
        sp::PolyMoeGroups ga{}, gb{};
        CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));

        // Verify bit-exact pairwise sum for finite rows 5..7 rl and rows 3..7 sg, plus NaN/+INF/-INF propagation.
        EXPECT(std::memcmp(rl.data() + 5 * kNout1, hlg_ref.data() + 5 * kNout1, 3 * kNout1 * sizeof(float)) == 0,
               "KParts=kSK rl matches host balanced pairwise tree bit-for-bit (including -0.0f)");
        EXPECT(std::isnan(sg[0]) && std::isinf(sg[1]) && sg[1] > 0.0f && std::isinf(sg[2]) && sg[2] < 0.0f,
               "KParts=kSK sg propagates NaN/+INF/-INF from sk=7/sk=15");
        EXPECT(std::memcmp(sg.data() + 3, hsg_ref.data() + 3, 5 * sizeof(float)) == 0,
               "KParts=kSK sg matches host balanced pairwise tree bit-for-bit (including -0.0f)");
        int sk_hm = 0;
        float sk_we = 0.0f;
        for (int i = 0; i < R * kNused; ++i) {
            if (id[i] != id_r[i]) ++sk_hm;
            sk_we = std::max(sk_we, std::fabs(wt[i] - wt_r[i]));
        }
        EXPECT(sk_hm == 0 && sk_we <= 1e-6f, "KParts=kSK hostile NaN/+INF/-INF/+INF+(-INF)/-0/+0 exact parity");
        EXPECT(id[5 * kNused + 0] == 3 && id[5 * kNused + 1] == 7 && id[5 * kNused + 2] == 9,
               "KParts=kSK row 5 -0.0f vs +0.0f lowest-ID tie-break");
        EXPECT(groups_equiv(ga, gb, R * kNused) && groups_slots_sorted(ga, R * kNused),
               "KParts=kSK hostile PolyMoeGroups exact match + strictly ascending ent_slot");

        // Verify dy1_sk and dy2_sk were completely self-reset to exact bit-zero (+0.0f, 0x00000000u).
        std::vector<float> hy1_after(hy1_sk.size()), hy2_after(hy2_sk.size());
        CK(cudaMemcpy(hy1_after.data(), dy1_sk, hy1_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy2_after.data(), dy2_sk, hy2_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad1 = 0, bad2 = 0;
        for (float v : hy1_after) { uint32_t u; std::memcpy(&u, &v, 4); if (u != 0u) ++bad1; }
        for (float v : hy2_after) { uint32_t u; std::memcpy(&u, &v, 4); if (u != 0u) ++bad2; }
        EXPECT(bad1 == 0 && bad2 == 0, "KParts=kSK self-resets all split-K scratch slots to exact +0.0f");

        CK(cudaFree(dy1_sk));
        CK(cudaFree(dy2_sk));
        CK(cudaFree(dlg_ref));
    }

    // 4b. Hostile x values through full tf32x2_sk16_moe_router_kernel (including 0x7f7ff000/-0x7f7ff000 overflow guard).
    {
        std::vector<uint16_t> hw1_id(size_t(kNout1) * kNin, 0u), hw2_id(kNin, 0u);
        const uint16_t bf16_one = 0x3f80u;
        for (int o = 0; o < kNout1; ++o) hw1_id[size_t(o) * kNin + 0] = bf16_one;
        hw2_id[0] = bf16_one;
        uint16_t *dw1i = nullptr, *dw2i = nullptr;
        CK(cudaMalloc(&dw1i, hw1_id.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&dw2i, hw2_id.size() * sizeof(uint16_t)));
        CK(cudaMemcpyAsync(dw1i, hw1_id.data(), hw1_id.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dw2i, hw2_id.data(), hw2_id.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));

        constexpr int RH = 8;
        auto from_bits = [](uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; };
        std::vector<float> hxh(size_t(RH) * kNin, 0.0f);
        hxh[0 * kNin + 0] = from_bits(0x7f7ff000u);  // +max rounding edge (must stay finite, not +INF)
        hxh[1 * kNin + 0] = from_bits(0xff7ff000u);  // -max rounding edge (must stay finite, not -INF)
        hxh[2 * kNin + 0] = FLT_MAX;
        hxh[3 * kNin + 0] = -FLT_MAX;
        hxh[4 * kNin + 0] = 1e-42f;                  // subnormal
        hxh[5 * kNin + 0] = std::numeric_limits<float>::quiet_NaN();
        hxh[6 * kNin + 0] = std::numeric_limits<float>::infinity();
        hxh[7 * kNin + 0] = -std::numeric_limits<float>::infinity();
        CK(cudaMemcpyAsync(d_x, hxh.data(), hxh.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        const bool ok_h = sp::cuda_sm120_moe_router_bf16_shgate_route(
            &owner_a, 0, kLayers, use_all_cached, false, dw1i, dw2i, d_x, d_rl, d_sg, d_ids, d_wts, d_grp,
            kNin, kNout1, kNused, RH, st);
        CK(cudaStreamSynchronize(st));
        EXPECT(ok_h, "hostile x full-kernel launch");
        std::vector<float> rl(RH * kNout1), sg(RH), wt(RH * kNused);
        std::vector<int32_t> id(RH * kNused);
        CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < 5; ++r) {
            EXPECT(std::isfinite(rl[r * kNout1 + 0]) && std::isfinite(sg[r]),
                   "hostile finite/edge x stays finite in full kernel (no TF32 +-INF overflow)");
        }
        EXPECT(rl[0 * kNout1 + 0] == from_bits(0x7f7ff000u) && rl[1 * kNout1 + 0] == from_bits(0xff7ff000u),
               "0x7f7ff000 / -0x7f7ff000 exact finite preservation");
        for (int i = 0; i < RH * kNused; ++i) {
            EXPECT(id[i] >= 0 && id[i] < kNout1 && std::isfinite(wt[i]), "hostile x ids in-range & weights finite");
        }
        verify_scratch_zeroed(&owner_a);
        CK(cudaFree(dw1i));
        CK(cudaFree(dw2i));
    }

    // 4c. n_layers growth check (prepare 2 -> launch layer 1 -> grow to 6 -> launch layer 5).
    {
        int owner_grow = 0;
        EXPECT(sp::cuda_sm120_moe_router_prepare(&owner_grow, 2, kNin, kNout1, kNused, use_all_cached, false, st), "prepare grow=2");
        std::vector<float> hx(size_t(4) * kNin);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        EXPECT(sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_grow, 1, 2, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "launch grow=2 layer 1");
        EXPECT(sp::cuda_sm120_moe_router_prepare(&owner_grow, 6, kNin, kNout1, kNused, use_all_cached, false, st), "prepare grow=6");
        ref_gemv_bf16_wide<<<257, 256, 0, st>>>(d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, 4);
        ref_route_kernel<<<4, 32, 0, st>>>(d_rl_ref, 4, d_ids_ref, d_wts_ref);
        ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, 4 * kNused, d_grp_ref);
        EXPECT(sp::cuda_sm120_moe_router_bf16_shgate_route(&owner_grow, 5, 6, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts, d_grp, kNin, kNout1, kNused, 4, st), "launch grow=6 layer 5");
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> id(4 * kNused), id_r(4 * kNused);
        CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
        EXPECT(id == id_r, "n_layers growth parity");
        verify_scratch_zeroed(&owner_grow);
        sp::cuda_sm120_moe_router_release(&owner_grow);
    }

    // 5. 50x CUDA Graph replay with alternating R (1..8) and mutated x; verify ALL outputs every replay + multi-owner isolation.
    {
        EXPECT(sp::cuda_sm120_moe_router_prepare(&owner_b, kLayers, kNin, kNout1, kNused, use_all_cached, false, st), "prepare B");
        cudaGraphExec_t execs[9]{};
        for (int rows = 1; rows <= 8; ++rows) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const bool ok = sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, rows % kLayers, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                rows >= 2 ? static_cast<void*>(d_grp) : nullptr, kNin, kNout1, kNused, rows, st);
            EXPECT(ok, "capture graph");
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&execs[rows], g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
        }
        const int seq[] = {8, 1, 5, 3, 7, 2, 6, 4};
        for (int iter = 0; iter < 50; ++iter) {
            const int rows = seq[iter & 7];
            std::vector<float> hx(size_t(rows) * kNin);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            CK(cudaGraphLaunch(execs[rows], st));
            // Interleave owner_b on layer 0 to confirm zero cross-talk and compare ALL outputs every iteration
            const bool ok_b = sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_b, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, d_ids_ref, d_wts_ref,
                rows >= 2 ? static_cast<void*>(d_grp_ref) : nullptr, kNin, kNout1, kNused, rows, st);
            EXPECT(ok_b, "owner_b interleaved launch");
            CK(cudaStreamSynchronize(st));

            std::vector<float> rl_a(rows * kNout1), rl_b(rows * kNout1), sg_a(rows), sg_b(rows);
            std::vector<float> wt_a(rows * kNused), wt_b(rows * kNused);
            std::vector<int32_t> id_a(rows * kNused), id_b(rows * kNused);
            CK(cudaMemcpy(rl_a.data(), d_rl, rl_a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rl_b.data(), d_rl_ref, rl_b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg_a.data(), d_sg, sg_a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg_b.data(), d_sg_ref, sg_b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id_a.data(), d_ids, id_a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id_b.data(), d_ids_ref, id_b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt_a.data(), d_wts, wt_a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt_b.data(), d_wts_ref, wt_b.size() * 4, cudaMemcpyDeviceToHost));
            EXPECT(std::memcmp(rl_a.data(), rl_b.data(), rl_a.size() * sizeof(float)) == 0 &&
                   std::memcmp(sg_a.data(), sg_b.data(), sg_a.size() * sizeof(float)) == 0 &&
                   std::memcmp(id_a.data(), id_b.data(), id_a.size() * sizeof(int32_t)) == 0 &&
                   std::memcmp(wt_a.data(), wt_b.data(), wt_a.size() * sizeof(float)) == 0,
                   "replay rl/sg/ids/wts bit-exact vs owner_b");
            if (rows >= 2) {
                sp::PolyMoeGroups ga{}, gb{};
                CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
                EXPECT(groups_bit_exact(ga, gb, rows * kNused) && groups_slots_sorted(ga, rows * kNused),
                       "replay PolyMoeGroups bit-exact + ascending slots vs owner_b");
            }
        }
        verify_scratch_zeroed(&owner_a);
        verify_scratch_zeroed(&owner_b);
        for (int rows = 1; rows <= 8; ++rows) CK(cudaGraphExecDestroy(execs[rows]));

        // 5b. 10x CUDA Graph replay with grp_dst == nullptr for rows = {4, 8} (partial-VRAM path).
        for (int rows : {4, 8}) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const bool ok = sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, rows % kLayers, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                nullptr, kNin, kNout1, kNused, rows, st);
            EXPECT(ok, "capture grp_dst == nullptr graph");
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            for (int iter = 0; iter < 10; ++iter) {
                std::vector<float> hx(size_t(rows) * kNin);
                for (auto& v : hx) v = nd(rng);
                CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                CK(cudaGraphLaunch(gx, st));
                const bool ok_b = sp::cuda_sm120_moe_router_bf16_shgate_route(
                    &owner_b, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, d_ids_ref, d_wts_ref,
                    nullptr, kNin, kNout1, kNused, rows, st);
                EXPECT(ok_b, "owner_b grp_dst == nullptr replay ref");
                CK(cudaStreamSynchronize(st));
                std::vector<int32_t> id_a(rows * kNused), id_b(rows * kNused);
                CK(cudaMemcpy(id_a.data(), d_ids, id_a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id_b.data(), d_ids_ref, id_b.size() * 4, cudaMemcpyDeviceToHost));
                EXPECT(id_a == id_b, "grp_dst == nullptr graph replay exact id match");
            }
            CK(cudaGraphExecDestroy(gx));
        }
        verify_scratch_zeroed(&owner_a);
        verify_scratch_zeroed(&owner_b);
    }

    // 6. 50x bitwise-determinism regression test for R=1 and R=8 (both direct launch & CUDA Graph replay),
    //    plus same-layer R=8 -> R=1 alternating scratch zero-reset check and quick 40L latency readout.
    float us_40l_r1 = 0.0f, us_40l_r8 = 0.0f;
    {
        for (int rows : {1, 8}) {
            std::vector<float> hx(size_t(rows) * kNin);
            if (rows == 1) {
                for (auto& v : hx) v = nd(rng);
            } else {
                // Mix correlated tokens (0..4, triggering hot multi-tile experts c >= 4) and independent tokens (5..7).
                std::vector<float> base(kNin);
                for (auto& v : base) v = nd(rng);
                for (int r = 0; r < 5; ++r) {
                    for (int c = 0; c < kNin; ++c) hx[size_t(r) * kNin + c] = base[c] + 0.10f * nd(rng);
                }
                for (int r = 5; r < rows; ++r) {
                    for (int c = 0; c < kNin; ++c) hx[size_t(r) * kNin + c] = nd(rng);
                }
            }
            CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            void* grp_dst = (rows >= 2) ? static_cast<void*>(d_grp) : nullptr;

            std::vector<float> rl0(rows * kNout1), sg0(rows), wt0(rows * kNused);
            std::vector<int32_t> id0(rows * kNused);
            sp::PolyMoeGroups grp0{};

            auto poison_outputs = [&](int iter) {
                const int pat = (0xa5 ^ iter) & 0xff;
                CK(cudaMemsetAsync(d_rl, pat, size_t(rows) * kNout1 * sizeof(float), st));
                CK(cudaMemsetAsync(d_sg, pat, size_t(rows) * sizeof(float), st));
                CK(cudaMemsetAsync(d_ids, pat, size_t(rows) * kNused * sizeof(int32_t), st));
                CK(cudaMemsetAsync(d_wts, pat, size_t(rows) * kNused * sizeof(float), st));
                if (grp_dst) CK(cudaMemsetAsync(d_grp, pat, sizeof(sp::PolyMoeGroups), st));
            };

            // 6a. 50x direct launch on layer 0.
            int direct_diffs = 0;
            for (int iter = 0; iter < 50; ++iter) {
                poison_outputs(iter);
                const bool ok = sp::cuda_sm120_moe_router_bf16_shgate_route(
                    &owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                    grp_dst, kNin, kNout1, kNused, rows, st);
                EXPECT(ok, "50x direct determinism launch");
                CK(cudaStreamSynchronize(st));

                std::vector<float> rl(rows * kNout1), sg(rows), wt(rows * kNused);
                std::vector<int32_t> id(rows * kNused);
                sp::PolyMoeGroups ga{};
                CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
                if (grp_dst) CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));

                if (iter == 0) {
                    rl0 = rl; sg0 = sg; id0 = id; wt0 = wt; grp0 = ga;
                    if (grp_dst) {
                        EXPECT(groups_slots_sorted(grp0, rows * kNused), "det R=8 ent_slot strictly ascending");
                        bool saw_hot = false;
                        for (int g = 0; g + 1 < grp0.n_groups; ++g) {
                            if (grp0.grp_expert[g] == grp0.grp_expert[g + 1]) saw_hot = true;
                        }
                        EXPECT(saw_hot, "det R=8 exercised hot-expert multi-tile grouping");
                    }
                } else {
                    if (std::memcmp(rl.data(), rl0.data(), rl.size() * sizeof(float)) != 0 ||
                        std::memcmp(sg.data(), sg0.data(), sg.size() * sizeof(float)) != 0 ||
                        std::memcmp(id.data(), id0.data(), id.size() * sizeof(int32_t)) != 0 ||
                        std::memcmp(wt.data(), wt0.data(), wt.size() * sizeof(float)) != 0 ||
                        (grp_dst && !groups_bit_exact(ga, grp0, rows * kNused))) {
                        ++direct_diffs;
                    }
                }
            }
            EXPECT(direct_diffs == 0, "50x direct launch bitwise determinism (memcmp == 0)");

            // 6b. 50x CUDA Graph replay on layer 0, compared bit-for-bit against direct golden.
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const bool cap_ok = sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                grp_dst, kNin, kNout1, kNused, rows, st);
            EXPECT(cap_ok, "50x graph determinism capture");
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));

            int graph_diffs = 0;
            for (int iter = 0; iter < 50; ++iter) {
                poison_outputs(iter + 64);
                CK(cudaGraphLaunch(gx, st));
                CK(cudaStreamSynchronize(st));

                std::vector<float> rl(rows * kNout1), sg(rows), wt(rows * kNused);
                std::vector<int32_t> id(rows * kNused);
                sp::PolyMoeGroups ga{};
                CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
                if (grp_dst) CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));

                if (std::memcmp(rl.data(), rl0.data(), rl.size() * sizeof(float)) != 0 ||
                    std::memcmp(sg.data(), sg0.data(), sg.size() * sizeof(float)) != 0 ||
                    std::memcmp(id.data(), id0.data(), id.size() * sizeof(int32_t)) != 0 ||
                    std::memcmp(wt.data(), wt0.data(), wt.size() * sizeof(float)) != 0 ||
                    (grp_dst && !groups_bit_exact(ga, grp0, rows * kNused))) {
                    ++graph_diffs;
                }
            }
            EXPECT(graph_diffs == 0, "50x CUDA Graph replay bitwise determinism vs direct (memcmp == 0)");

            // Quick 40-launch timing check (warm L2 CUDA Graph replay).
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            for (int w = 0; w < 8; ++w) CK(cudaGraphLaunch(gx, st));
            CK(cudaEventRecord(ev0, st));
            for (int r = 0; r < 40; ++r) CK(cudaGraphLaunch(gx, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (rows == 1) us_40l_r1 = ms * 1000.0f;
            else us_40l_r8 = ms * 1000.0f;
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
            CK(cudaGraphExecDestroy(gx));
            verify_scratch_zeroed(&owner_a);
        }

        // 6c. Same-layer alternating R=8 -> R=1 (layer 0) confirms zero stale partials survive across rows shrinkage.
        {
            std::vector<float> hx8(size_t(8) * kNin);
            for (auto& v : hx8) v = nd(rng);
            CK(cudaMemcpyAsync(d_x, hx8.data(), hx8.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            EXPECT(sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                d_grp, kNin, kNout1, kNused, 8, st), "same-layer R=8 launch");
            CK(cudaStreamSynchronize(st));
            verify_scratch_zeroed(&owner_a);
            EXPECT(sp::cuda_sm120_moe_router_bf16_shgate_route(
                &owner_a, 0, kLayers, use_all_cached, false, d_w1, d_w2, d_x, d_rl, d_sg, d_ids, d_wts,
                nullptr, kNin, kNout1, kNused, 1, st), "same-layer R=1 after R=8 launch");
            CK(cudaStreamSynchronize(st));
            verify_scratch_zeroed(&owner_a);
        }
    }

    // 7. Direct router_vec4_gemv_256_fused_kernel parity (R=1,2,3,4,8), hostile x, ties, 2x graph replay & done==0.
    {
        namespace d = sp::moe_router_sm120_detail;
        uint32_t* d_vdone = nullptr;
        CK(cudaMalloc(&d_vdone, sizeof(uint32_t)));
        CK(cudaMemsetAsync(d_vdone, 0, sizeof(uint32_t), st));

        for (int rows = 1; rows <= 8; ++rows) {
            std::vector<float> hx(size_t(rows) * kNin);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(d_rl, 0xff, size_t(rows) * kNout1 * sizeof(float), st));
            CK(cudaMemsetAsync(d_sg, 0xff, size_t(rows) * sizeof(float), st));
            CK(cudaMemsetAsync(d_ids, 0xff, size_t(rows) * kNused * sizeof(int32_t), st));
            CK(cudaMemsetAsync(d_wts, 0xff, size_t(rows) * kNused * sizeof(float), st));
            CK(cudaMemsetAsync(d_grp, 0xff, sizeof(sp::PolyMoeGroups), st));

            ref_gemv_bf16_wide<<<257, 256, 0, st>>>(d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, rows);
            ref_route_kernel<<<rows, 32, 0, st>>>(d_rl_ref, rows, d_ids_ref, d_wts_ref);
            if (rows >= 2) ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, rows * kNused, d_grp_ref);
            sp::PolyMoeGroups* grp_p = (rows >= 2) ? d_grp : nullptr;
            d::launch_router_vec4_gemv_256_fused(rows, d_w1, d_w2, d_x, d_vdone, d_rl, d_sg, d_ids, d_wts, grp_p, st);
            CK(cudaStreamSynchronize(st));

            std::vector<float> rl(rows * kNout1), rl_r(rows * kNout1), sg(rows), sg_r(rows);
            std::vector<float> wt(rows * kNused), wt_r(rows * kNused);
            std::vector<int32_t> id(rows * kNused), id_r(rows * kNused);
            uint32_t done_after = 99u;
            CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rl_r.data(), d_rl_ref, rl_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg_r.data(), d_sg_ref, sg_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&done_after, d_vdone, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            float erl = 0.0f, esg = 0.0f, ew = 0.0f;
            for (size_t i = 0; i < rl.size(); ++i) erl = std::max(erl, std::fabs(rl[i] - rl_r[i]));
            for (size_t i = 0; i < sg.size(); ++i) esg = std::max(esg, std::fabs(sg[i] - sg_r[i]));
            for (size_t i = 0; i < wt.size(); ++i) ew = std::max(ew, std::fabs(wt[i] - wt_r[i]));
            EXPECT(erl <= 1e-5f && esg <= 1e-5f && ew <= 1e-5f && id == id_r && done_after == 0u,
                   "vec4_gemv_256_fused parity + done==0");
            if (rows >= 2) {
                sp::PolyMoeGroups ga{}, gb{};
                CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
                EXPECT(groups_equiv(ga, gb, rows * kNused) && groups_slots_sorted(ga, rows * kNused),
                       "vec4_gemv_256_fused PolyMoeGroups exact match + ascending slots");
            }
        }

        // Exact ties (all rows identical BF16 -> lowest expert IDs 0..7 win).
        {
            std::vector<uint16_t> hw_tie(size_t(kNout1) * kNin, 0x3c00u);
            std::vector<float> hx_tie(size_t(2) * kNin, 1.0f);
            uint16_t* dw_tie = nullptr;
            CK(cudaMalloc(&dw_tie, hw_tie.size() * sizeof(uint16_t)));
            CK(cudaMemcpyAsync(dw_tie, hw_tie.data(), hw_tie.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_x, hx_tie.data(), hx_tie.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            d::launch_router_vec4_gemv_256_fused(2, dw_tie, d_w2, d_x, d_vdone, d_rl, d_sg, d_ids, d_wts, d_grp, st);
            CK(cudaStreamSynchronize(st));
            std::vector<int32_t> id(2 * kNused);
            uint32_t done_after = 99u;
            CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&done_after, d_vdone, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            bool tie_ok = (done_after == 0u);
            for (int r = 0; r < 2; ++r) {
                for (int j = 0; j < kNused; ++j) tie_ok = tie_ok && (id[r * kNused + j] == j);
            }
            EXPECT(tie_ok, "vec4_gemv_256_fused exact tie picks lowest IDs 0..7 + done==0");
            CK(cudaFree(dw_tie));
        }

        // Hostile x values through vec4_gemv_256_fused (0x7f7ff000 / -0x7f7ff000 / FLT_MAX / -0.0f / NaN / +Inf / -Inf / +Inf+(-Inf)).
        {
            std::vector<uint16_t> hw1_id(size_t(kNout1) * kNin, 0u), hw2_id(kNin, 0u);
            for (int o = 0; o < kNout1; ++o) {
                hw1_id[size_t(o) * kNin + 0] = 0x3f80u;
                hw1_id[size_t(o) * kNin + 1] = 0x3f80u;
            }
            hw2_id[0] = 0x3f80u;
            hw2_id[1] = 0x3f80u;
            uint16_t *dw1i = nullptr, *dw2i = nullptr;
            CK(cudaMalloc(&dw1i, hw1_id.size() * sizeof(uint16_t)));
            CK(cudaMalloc(&dw2i, hw2_id.size() * sizeof(uint16_t)));
            CK(cudaMemcpyAsync(dw1i, hw1_id.data(), hw1_id.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(dw2i, hw2_id.data(), hw2_id.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            auto from_bits = [](uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; };
            std::vector<float> hxh(size_t(8) * kNin, 0.0f);
            hxh[0 * kNin + 0] = from_bits(0x7f7ff000u);
            hxh[1 * kNin + 0] = from_bits(0xff7ff000u);
            hxh[2 * kNin + 0] = FLT_MAX;
            hxh[3 * kNin + 0] = -0.0f;
            hxh[3 * kNin + 1] = -0.0f;
            hxh[4 * kNin + 0] = std::numeric_limits<float>::quiet_NaN();
            hxh[5 * kNin + 0] = std::numeric_limits<float>::infinity();
            hxh[6 * kNin + 0] = -std::numeric_limits<float>::infinity();
            hxh[7 * kNin + 0] = std::numeric_limits<float>::infinity();
            hxh[7 * kNin + 1] = -std::numeric_limits<float>::infinity();  // +INF + (-INF) = NaN
            CK(cudaMemcpyAsync(d_x, hxh.data(), hxh.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            ref_gemv_bf16_wide<<<257, 256, 0, st>>>(dw1i, dw2i, d_x, d_rl_ref, d_sg_ref, 8);
            ref_route_kernel<<<8, 32, 0, st>>>(d_rl_ref, 8, d_ids_ref, d_wts_ref);
            d::launch_router_vec4_gemv_256_fused(8, dw1i, dw2i, d_x, d_vdone, d_rl, d_sg, d_ids, d_wts, d_grp, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> rl(8 * kNout1), sg(8), wt(8 * kNused), wt_r(8 * kNused);
            std::vector<int32_t> id(8 * kNused), id_r(8 * kNused);
            uint32_t done_after = 99u;
            CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&done_after, d_vdone, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            EXPECT(rl[0 * kNout1] == from_bits(0x7f7ff000u) && rl[1 * kNout1] == from_bits(0xff7ff000u) &&
                   std::isfinite(rl[2 * kNout1]) && std::isfinite(sg[0]) && std::isfinite(sg[1]) &&
                   std::isnan(rl[4 * kNout1]) && std::isinf(rl[5 * kNout1]) && rl[5 * kNout1] > 0.0f &&
                   std::isinf(rl[6 * kNout1]) && rl[6 * kNout1] < 0.0f && std::isnan(rl[7 * kNout1]) &&
                   done_after == 0u,
                   "vec4_gemv_256_fused hostile x preservation + -0/+INF+-INF + done==0");
            bool degen_ok = (id == id_r);
            for (int r : {4, 5, 6, 7}) {
                for (int j = 0; j < kNused; ++j) {
                    degen_ok = degen_ok && (id[r * kNused + j] == j) && (wt[r * kNused + j] == 0.0f);
                }
            }
            for (int i = 0; i < 8 * kNused; ++i) {
                degen_ok = degen_ok && (id[i] >= 0 && id[i] < kNout1 && std::isfinite(wt[i]) && wt[i] == wt_r[i]);
            }
            EXPECT(degen_ok, "vec4_gemv_256_fused hostile NaN/+INF/-INF/+INF+-INF/-0 exact parity with ref");
            CK(cudaFree(dw1i));
            CK(cudaFree(dw2i));
        }

        // 2x CUDA Graph replay with 0xff output poison and mutated x across ALL R=1..8.
        for (int rows = 1; rows <= 8; ++rows) {
            sp::PolyMoeGroups* grp_p = (rows >= 2) ? d_grp : nullptr;
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            d::launch_router_vec4_gemv_256_fused(rows, d_w1, d_w2, d_x, d_vdone, d_rl, d_sg, d_ids, d_wts, grp_p, st);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> hx(size_t(rows) * kNin);
                for (auto& v : hx) v = nd(rng);
                CK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                CK(cudaMemsetAsync(d_rl, 0xff, size_t(rows) * kNout1 * sizeof(float), st));
                CK(cudaMemsetAsync(d_sg, 0xff, size_t(rows) * sizeof(float), st));
                CK(cudaMemsetAsync(d_ids, 0xff, size_t(rows) * kNused * sizeof(int32_t), st));
                CK(cudaMemsetAsync(d_wts, 0xff, size_t(rows) * kNused * sizeof(float), st));
                if (grp_p) CK(cudaMemsetAsync(d_grp, 0xff, sizeof(sp::PolyMoeGroups), st));
                CK(cudaGraphLaunch(gx, st));
                ref_gemv_bf16_wide<<<257, 256, 0, st>>>(d_w1, d_w2, d_x, d_rl_ref, d_sg_ref, rows);
                ref_route_kernel<<<rows, 32, 0, st>>>(d_rl_ref, rows, d_ids_ref, d_wts_ref);
                if (rows >= 2) ref_group_par_tiled4<<<1, 512, 0, st>>>(d_ids_ref, rows * kNused, d_grp_ref);
                CK(cudaStreamSynchronize(st));
                std::vector<float> rl(rows * kNout1), rl_r(rows * kNout1), sg(rows), sg_r(rows);
                std::vector<float> wt(rows * kNused), wt_r(rows * kNused);
                std::vector<int32_t> id(rows * kNused), id_r(rows * kNused);
                uint32_t done_after = 99u;
                CK(cudaMemcpy(rl.data(), d_rl, rl.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rl_r.data(), d_rl_ref, rl_r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sg.data(), d_sg, sg.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sg_r.data(), d_sg_ref, sg_r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id.data(), d_ids, id.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id_r.data(), d_ids_ref, id_r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wt.data(), d_wts, wt.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wt_r.data(), d_wts_ref, wt_r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&done_after, d_vdone, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                float erl = 0.0f, esg = 0.0f, ew = 0.0f;
                for (size_t i = 0; i < rl.size(); ++i) erl = std::max(erl, std::fabs(rl[i] - rl_r[i]));
                for (size_t i = 0; i < sg.size(); ++i) esg = std::max(esg, std::fabs(sg[i] - sg_r[i]));
                for (size_t i = 0; i < wt.size(); ++i) ew = std::max(ew, std::fabs(wt[i] - wt_r[i]));
                EXPECT(erl <= 1e-5f && esg <= 1e-5f && ew <= 1e-5f && id == id_r && done_after == 0u,
                       "vec4_gemv_256_fused 2x graph replay rl/sg/ids/wts parity + done==0");
                if (grp_p) {
                    sp::PolyMoeGroups ga{}, gb{};
                    CK(cudaMemcpy(&ga, d_grp, sizeof(ga), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&gb, d_grp_ref, sizeof(gb), cudaMemcpyDeviceToHost));
                    EXPECT(groups_equiv(ga, gb, rows * kNused) && groups_slots_sorted(ga, rows * kNused),
                           "vec4_gemv_256_fused 2x graph replay PolyMoeGroups match + ascending slots");
                }
            }
            CK(cudaGraphExecDestroy(gx));
        }

        cudaFuncAttributes fa1{}, fa3{}, fa8{};
        CK(cudaFuncGetAttributes(&fa1, d::router_vec4_gemv_256_fused_kernel<1>));
        CK(cudaFuncGetAttributes(&fa3, d::router_vec4_gemv_256_fused_kernel<3>));
        CK(cudaFuncGetAttributes(&fa8, d::router_vec4_gemv_256_fused_kernel<8>));
        EXPECT(fa1.localSizeBytes == 0 && fa3.localSizeBytes == 0 && fa8.localSizeBytes == 0,
               "vec4_gemv_256_fused zero local/stack/spill bytes");
        CK(cudaFree(d_vdone));
    }

    cudaFuncAttributes fa{};
    CK(cudaFuncGetAttributes(&fa, sp::moe_router_sm120_detail::tf32x2_sk16_moe_router_kernel));

    sp::cuda_sm120_moe_router_release(&owner_a);
    sp::cuda_sm120_moe_router_release(&owner_b);
    sp::cuda_sm120_moe_router_release(&owner_uncap);
    CK(cudaFree(d_w1)); CK(cudaFree(d_w2)); CK(cudaFree(d_x));
    CK(cudaFree(d_rl)); CK(cudaFree(d_sg)); CK(cudaFree(d_ids)); CK(cudaFree(d_wts)); CK(cudaFree(d_grp));
    CK(cudaFree(d_rl_ref)); CK(cudaFree(d_sg_ref)); CK(cudaFree(d_ids_ref)); CK(cudaFree(d_wts_ref)); CK(cudaFree(d_grp_ref));
    CK(cudaStreamDestroy(st));

    std::printf("moe_router_sm120_test: worst_rl=%.3e worst_sg=%.3e worst_w=%.3e "
                "regs=%d local=%zuB smem=%zuB warm40L_r1=%.1fus warm40L_r8=%.1fus failures=%d\n",
                worst_rl, worst_sg, worst_w, fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes,
                us_40l_r1, us_40l_r8, g_failures);
    return g_failures == 0 ? 0 : 1;
}
