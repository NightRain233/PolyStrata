// src/poly/qwen4_gdn_mid_chain_test.cu - GPU parity, dynamic grid, CUDA Graph multi-replay,
// and rollback tests for cross-gen SM80+/SM120 persistent 1-kernel GDN mid-chain (D4A).
#include "cuda_hw_topo.hpp"
#include "cuda_sm120_solo_decode_policy.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gdn_mid_chain.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::poly;

#define CK(expr)                                                                                 \
    do {                                                                                         \
        const cudaError_t _e = (expr);                                                           \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct Q81BlockHost {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockHost) == 36, "Q81BlockHost must be 36B");

constexpr int kNEmbd = 2048;
constexpr int kKHeads = 16;
constexpr int kVHeads = 32;
constexpr int kSDim = 128;
constexpr int kConvDim = (2 * kKHeads + kVHeads) * kSDim;  // 8192
constexpr int kDInner = kVHeads * kSDim;                   // 4096
constexpr int kQgDim = kConvDim + kDInner;                 // 12288
constexpr int kBaDim = 2 * kVHeads;                        // 64
constexpr int kNbEmbd = kNEmbd / 32;                       // 64
constexpr int kNbInner = kDInner / 32;                     // 128

float next_rand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) * (1.0f / static_cast<float>(1 << 23));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<uint8_t> make_q8_planes(int rows, int cols, uint32_t& seed) {
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t scale_elems = static_cast<size_t>(rows) * static_cast<size_t>(cols / 32);
    std::vector<uint8_t> buf(code_bytes + scale_elems * sizeof(uint16_t));
    auto* codes = reinterpret_cast<int8_t*>(buf.data());
    auto* scales = reinterpret_cast<__half*>(buf.data() + code_bytes);
    for (size_t i = 0; i < code_bytes; ++i) {
        codes[i] = static_cast<int8_t>(std::round(next_rand(seed) * 60.0f));
    }
    for (size_t i = 0; i < scale_elems; ++i) {
        scales[i] = __float2half(0.002f + 0.001f * std::fabs(next_rand(seed)));
    }
    return buf;
}

std::vector<Q81BlockHost> make_xq(int rows, uint32_t& seed) {
    std::vector<Q81BlockHost> out(static_cast<size_t>(rows) * kNbEmbd);
    for (auto& blk : out) {
        const float d = 0.01f + 0.005f * std::fabs(next_rand(seed));
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int q = static_cast<int>(std::round(next_rand(seed) * 100.0f));
            blk.qs[i] = static_cast<int8_t>(q);
            sum += d * static_cast<float>(q);
        }
        const __half dh = __float2half(d);
        const __half sh = __float2half(sum);
        std::memcpy(&blk.d, &dh, 2);
        std::memcpy(&blk.s, &sh, 2);
    }
    return out;
}

__global__ void pdl_prod_xq_kernel(const uint4* src, uint4* dst, int n_u4, int spin_iters) {
    strata::kernels::pdl_trigger();
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_u4) return;
    // Brief compute delay after pdl_trigger() forces dependent kernel to wait at pdl_wait()
    // before reading dst (catches any hoisted activation load immediately).
    float acc = static_cast<float>(idx & 15) * 1e-4f;
    for (int s = 0; s < spin_iters; ++s) acc = fmaf(acc, 0.9999f, 1e-6f);
    uint4 v = src[idx];
    if (acc < -1e20f) v.x ^= 1u;  // never taken; prevents dead-code elimination of spin loop
    dst[idx] = v;
}

__global__ void pdl_cons_bo_kernel(const float* bo_in, float* bo_out, int n) {
    strata::kernels::pdl_wait();
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) bo_out[idx] = bo_in[idx];
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("poly_gdn_mid_chain_test: no CUDA device (SKIP)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (!gdn_mid_chain_supported(0, kNEmbd, kKHeads, kVHeads, kSDim)) {
        std::printf("poly_gdn_mid_chain_test: device SM %d.%d (%d MPs) unsupported (SKIP)\n",
                    prop.major, prop.minor, prop.multiProcessorCount);
        return 77;
    }
    if (!gdn_mid_chain_warm(0)) {
        std::fprintf(stderr, "poly_gdn_mid_chain_test: gdn_mid_chain_warm(0) failed\n");
        return 1;
    }
    prefill_q8::warm_mmvq();
    prefill_q8::warmup_wide_tc(0);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    const float eps = 1e-6f;

    uint32_t seed = 1337u;
    const auto h_wqg = make_q8_planes(kQgDim, kNEmbd, seed);
    const auto h_wba = make_q8_planes(kBaDim, kNEmbd, seed);
    const auto h_wo = make_q8_planes(kNEmbd, kDInner, seed);

    std::vector<float> h_conv(kConvDim * 4), h_past(kConvDim * 3), h_dt(kVHeads), h_a(kVHeads),
        h_onorm(kSDim), h_state(static_cast<size_t>(kVHeads) * kSDim * kSDim);
    for (float& v : h_conv) v = next_rand(seed) * 0.25f;
    for (float& v : h_past) v = next_rand(seed) * 0.5f;
    for (float& v : h_dt) v = -0.5f + 0.2f * next_rand(seed);
    for (float& v : h_a) v = -0.2f - 0.1f * std::fabs(next_rand(seed));
    for (float& v : h_onorm) v = 0.8f + 0.4f * std::fabs(next_rand(seed));
    for (float& v : h_state) v = next_rand(seed) * 0.1f;

    void *d_wqg = nullptr, *d_wba = nullptr, *d_wo = nullptr;
    float *d_conv = nullptr, *d_past = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_onorm = nullptr, *d_state = nullptr;
    void *d_xq = nullptr, *d_yq0 = nullptr, *d_yq1 = nullptr;
    float *d_qg0 = nullptr, *d_ba0 = nullptr, *d_raw0 = nullptr, *d_qkv0 = nullptr, *d_al0 = nullptr, *d_be0 = nullptr;
    float *d_qg1 = nullptr, *d_ba1 = nullptr, *d_raw1 = nullptr, *d_qkv1 = nullptr, *d_al1 = nullptr, *d_be1 = nullptr;
    float *d_out_tmp = nullptr, *d_bo0 = nullptr, *d_bo1 = nullptr, *d_bo_yq1 = nullptr;
    uint32_t* d_flags = nullptr;

    CK(cudaMalloc(&d_wqg, h_wqg.size()));
    CK(cudaMalloc(&d_wba, h_wba.size()));
    CK(cudaMalloc(&d_wo, h_wo.size()));
    CK(cudaMalloc(&d_conv, h_conv.size() * sizeof(float)));
    CK(cudaMalloc(&d_past, h_past.size() * sizeof(float)));
    CK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CK(cudaMalloc(&d_onorm, h_onorm.size() * sizeof(float)));
    CK(cudaMalloc(&d_state, h_state.size() * sizeof(float)));

    CK(cudaMemcpy(d_wqg, h_wqg.data(), h_wqg.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wba, h_wba.data(), h_wba.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wo, h_wo.data(), h_wo.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_past, h_past.data(), h_past.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_onorm, h_onorm.data(), h_onorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice));

    CK(cudaMalloc(&d_xq, kGdnMidChainMaxRows * kNbEmbd * sizeof(Q81BlockHost)));
    CK(cudaMalloc(&d_yq0, kGdnMidChainMaxRows * kNbInner * sizeof(Q81BlockHost)));
    CK(cudaMalloc(&d_yq1, kGdnMidChainMaxRows * kNbInner * sizeof(Q81BlockHost)));
    CK(cudaMalloc(&d_qg0, kGdnMidChainMaxRows * kQgDim * sizeof(float)));
    CK(cudaMalloc(&d_qg1, kGdnMidChainMaxRows * kQgDim * sizeof(float)));
    CK(cudaMalloc(&d_ba0, kGdnMidChainMaxRows * kBaDim * sizeof(float)));
    CK(cudaMalloc(&d_ba1, kGdnMidChainMaxRows * kBaDim * sizeof(float)));
    CK(cudaMalloc(&d_raw0, kGdnMidChainMaxRows * kConvDim * sizeof(float)));
    CK(cudaMalloc(&d_raw1, kGdnMidChainMaxRows * kConvDim * sizeof(float)));
    CK(cudaMalloc(&d_qkv0, kGdnMidChainMaxRows * kConvDim * sizeof(float)));
    CK(cudaMalloc(&d_qkv1, kGdnMidChainMaxRows * kConvDim * sizeof(float)));
    CK(cudaMalloc(&d_al0, kGdnMidChainMaxRows * kVHeads * sizeof(float)));
    CK(cudaMalloc(&d_al1, kGdnMidChainMaxRows * kVHeads * sizeof(float)));
    CK(cudaMalloc(&d_be0, kGdnMidChainMaxRows * kVHeads * sizeof(float)));
    CK(cudaMalloc(&d_be1, kGdnMidChainMaxRows * kVHeads * sizeof(float)));
    CK(cudaMalloc(&d_out_tmp, kGdnMidChainMaxRows * kDInner * sizeof(float)));
    CK(cudaMalloc(&d_bo0, kGdnMidChainMaxRows * kNEmbd * sizeof(float)));
    CK(cudaMalloc(&d_bo1, kGdnMidChainMaxRows * kNEmbd * sizeof(float)));
    CK(cudaMalloc(&d_bo_yq1, kGdnMidChainMaxRows * kNEmbd * sizeof(float)));
    constexpr int kGraphLayers = 4;
    CK(cudaMalloc(&d_flags, static_cast<size_t>(kGraphLayers) * kGdnMidChainFlagsPerLayer * sizeof(uint32_t)));

    auto run_ref = [&](int T) {
        const prefill_q8::DecodeMat mats[2] = {
            {d_wqg, d_qg0, kQgDim, 1.0f},
            {d_wba, d_ba0, kBaDim, 1.0f},
        };
        prefill_q8::mmvq_multi(mats, 2, d_xq, kNEmbd, T, st);
        q4_gdn_decode_fused_ro(d_qg0, d_ba0, d_conv, d_past, d_raw0, d_qkv0, d_al0, d_be0, d_dt, d_a,
                               d_state, d_onorm, d_out_tmp, d_yq0, kSDim, kVHeads, kKHeads, T, eps, st, false);
        prefill_q8::mmvq(d_wo, d_yq0, d_bo0, kDInner, kNEmbd, T, st, 1.0f);
    };

    auto make_args = [&](int T, uint32_t* flg, int grid_ov) {
        GdnMidChainArgs a{};
        a.wqg_planes = d_wqg;
        a.wba_planes = d_wba;
        a.wo_planes = d_wo;
        a.conv_w = d_conv;
        a.past = d_past;
        a.dt = d_dt;
        a.a = d_a;
        a.state = d_state;
        a.o_norm = d_onorm;
        a.xq_in = d_xq;
        a.qkv_gate = d_qg1;
        a.beta_alpha = d_ba1;
        a.ro_raw_qkv = d_raw1;
        a.qkv_out = d_qkv1;
        a.alpha_out = d_al1;
        a.beta_out = d_be1;
        a.yq = d_yq1;
        a.bo = d_bo1;
        a.flags = flg;
        a.epoch = 1u;
        a.rows = T;
        a.eps = eps;
        a.grid_override = grid_ov;
        a.residency_verified = true;
        return a;
    };

    auto verify_all_outputs = [&](int T, int grid_ov, const char* tag) {
        // Run reference wo GEMM on the exact Q8_1 yq1 produced by the mid-chain kernel so Phase 3
        // is verified to <= 1e-4 independently of 1-ULP Q8_1 half-integer rounding ties.
        prefill_q8::mmvq(d_wo, d_yq1, d_bo_yq1, kDInner, kNEmbd, T, st, 1.0f);
        CK(cudaStreamSynchronize(st));

        std::vector<float> bo0(T * kNEmbd), bo1(T * kNEmbd), bo_yq1(T * kNEmbd);
        std::vector<Q81BlockHost> yq0(T * kNbInner), yq1(T * kNbInner);
        std::vector<float> qg0(T * kQgDim), qg1(T * kQgDim);
        std::vector<float> ba0(T * kBaDim), ba1(T * kBaDim);
        std::vector<float> raw0(T * kConvDim), raw1(T * kConvDim);
        std::vector<float> qkv0(T * kConvDim), qkv1(T * kConvDim);
        std::vector<float> al0(T * kVHeads), al1(T * kVHeads);
        std::vector<float> be0(T * kVHeads), be1(T * kVHeads);

        CK(cudaMemcpy(bo0.data(), d_bo0, bo0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bo1.data(), d_bo1, bo1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bo_yq1.data(), d_bo_yq1, bo_yq1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yq0.data(), d_yq0, yq0.size() * sizeof(Q81BlockHost), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yq1.data(), d_yq1, yq1.size() * sizeof(Q81BlockHost), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qg0.data(), d_qg0, qg0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qg1.data(), d_qg1, qg1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ba0.data(), d_ba0, ba0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ba1.data(), d_ba1, ba1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(raw0.data(), d_raw0, raw0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(raw1.data(), d_raw1, raw1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qkv0.data(), d_qkv0, qkv0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qkv1.data(), d_qkv1, qkv1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(al0.data(), d_al0, al0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(al1.data(), d_al1, al1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(be0.data(), d_be0, be0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(be1.data(), d_be1, be1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int yq_max_qdiff = 0;
        int yq_ndiff = 0;
        float yq_max_ddiff = 0.0f;
        for (size_t i = 0; i < yq0.size(); ++i) {
            __half h0, h1;
            std::memcpy(&h0, &yq0[i].d, 2);
            std::memcpy(&h1, &yq1[i].d, 2);
            yq_max_ddiff = std::max(yq_max_ddiff, std::fabs(__half2float(h0) - __half2float(h1)));
            for (int k = 0; k < 32; ++k) {
                const int d = std::abs(static_cast<int>(yq0[i].qs[k]) - static_cast<int>(yq1[i].qs[k]));
                if (d > 0) {
                    ++yq_ndiff;
                    yq_max_qdiff = std::max(yq_max_qdiff, d);
                }
            }
        }

        const float e_bo_p3 = max_abs_diff(bo_yq1, bo1);
        const float e_bo_e2e = max_abs_diff(bo0, bo1);
        const float e_qg = max_abs_diff(qg0, qg1);
        const float e_ba = max_abs_diff(ba0, ba1);
        const float e_raw = max_abs_diff(raw0, raw1);
        const float e_qkv = max_abs_diff(qkv0, qkv1);
        const float e_al = max_abs_diff(al0, al1);
        const float e_be = max_abs_diff(be0, be1);
        std::printf(
            "  [%s] T=%d G=%d max_abs: bo_p3=%.2e bo_e2e=%.2e yq(qdiff=%d n=%d d=%.1e) "
            "qg=%.2e ba=%.2e raw=%.2e qkv=%.2e al=%.2e be=%.2e\n",
            tag, T, grid_ov, e_bo_p3, e_bo_e2e, yq_max_qdiff, yq_ndiff, yq_max_ddiff,
            e_qg, e_ba, e_raw, e_qkv, e_al, e_be);
        constexpr float kTol = 1e-4f;
        const int max_tie_flips = std::max(8, (T * kDInner) / 1000);
        if (e_bo_p3 > kTol || e_qg > kTol || e_ba > kTol || e_raw > kTol || e_qkv > kTol ||
            e_al > kTol || e_be > kTol || yq_max_qdiff > 1 || yq_ndiff > max_tie_flips ||
            yq_max_ddiff > 1e-4f || e_bo_e2e > 2.5e-2f) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: FAILED tolerance on %s (T=%d G=%d)\n", tag, T, grid_ov);
            std::exit(1);
        }
    };

    // 1. Full T = 1..8 numerical parity on default dynamic grid + strict rec32/rec128 routing assertions.
    const auto& topo0 = cuda_detail::cuda_hw_topo(0);
    const bool expect_rec128_hw =
        !topo0.is_windows && !topo0.is_wddm &&
        topo0.sm_major == 12 && topo0.sm_minor == 0 &&
        topo0.total_vram_bytes >= (uint64_t(80) << 30) &&
        prop.multiProcessorCount >= 160 &&
        cuda_detail::cuda_autotune_enabled() &&
        gdn_mid_chain_rec128_compiled_for_test(0);
    const auto h_xq0 = make_xq(kGdnMidChainMaxRows, seed);
    CK(cudaMemcpy(d_xq, h_xq0.data(), h_xq0.size() * sizeof(Q81BlockHost), cudaMemcpyHostToDevice));
    gdn_mid_chain_reset_launch_counts_for_test();
    for (int T = 1; T <= kGdnMidChainMaxRows; ++T) {
        const uint64_t r32_before = gdn_mid_chain_rec32_launches_for_test();
        const uint64_t r128_before = gdn_mid_chain_rec128_launches_for_test();
        CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
        CK(cudaMemsetAsync(d_bo0, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        CK(cudaMemsetAsync(d_bo1, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        run_ref(T);
        const GdnMidChainArgs args = make_args(T, d_flags, 0);
        if (!gdn_mid_chain_run(args, st)) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: gdn_mid_chain_run failed for T=%d\n", T);
            return 1;
        }
        CK(cudaStreamSynchronize(st));
        const uint64_t d32 = gdn_mid_chain_rec32_launches_for_test() - r32_before;
        const uint64_t d128 = gdn_mid_chain_rec128_launches_for_test() - r128_before;
        const bool want128 = expect_rec128_hw && T >= 5;
        if (d32 != (want128 ? 0u : 1u) || d128 != (want128 ? 1u : 0u)) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: routing mismatch T=%d (d32=%llu d128=%llu want128=%d)\n",
                         T, (unsigned long long) d32, (unsigned long long) d128, want128 ? 1 : 0);
            return 1;
        }
        verify_all_outputs(T, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), want128 ? "parity128" : "parity32");
    }

    // 2. Dynamic CTA grid sweep across G < 128, 128 <= G < 160, and G >= 160 (strictly <= mp_count).
    const int grid_cases[] = {64, 114, 128, 160, 170, 188, 256};
    for (int G : grid_cases) {
        if (G > prop.multiProcessorCount) continue;
        for (int T : {4, 5, 8}) {
            const uint64_t r32_before = gdn_mid_chain_rec32_launches_for_test();
            const uint64_t r128_before = gdn_mid_chain_rec128_launches_for_test();
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            CK(cudaMemsetAsync(d_bo0, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
            CK(cudaMemsetAsync(d_bo1, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
            run_ref(T);
            const GdnMidChainArgs args = make_args(T, d_flags, G);
            if (!gdn_mid_chain_run(args, st)) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: gdn_mid_chain_run failed for T=%d G=%d\n", T, G);
                return 1;
            }
            CK(cudaStreamSynchronize(st));
            const uint64_t d32 = gdn_mid_chain_rec32_launches_for_test() - r32_before;
            const uint64_t d128 = gdn_mid_chain_rec128_launches_for_test() - r128_before;
            const bool want128 = expect_rec128_hw && G >= 160 && T >= 5;
            if (d32 != (want128 ? 0u : 1u) || d128 != (want128 ? 1u : 0u)) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: grid routing mismatch G=%d T=%d\n", G, T);
                return 1;
            }
            verify_all_outputs(T, G, want128 ? "grid128" : "grid32");
        }
    }

    // 3. Multi-layer CUDA Graph capture + 100x replay determinism with mutated xq_in, state, and past.
    {
        constexpr int T = 6;
        gdn_mid_chain_reset_launch_counts_for_test();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemsetAsync(d_flags, 0,
                           static_cast<size_t>(kGraphLayers) * kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
        for (int il = 0; il < kGraphLayers; ++il) {
            const GdnMidChainArgs args = make_args(T, d_flags + static_cast<size_t>(il) * kGdnMidChainFlagsPerLayer, 0);
            if (!gdn_mid_chain_run(args, st)) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: graph capture launch failed at layer %d\n", il);
                return 1;
            }
        }
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        if (expect_rec128_hw && gdn_mid_chain_rec128_launches_for_test() != static_cast<uint64_t>(kGraphLayers)) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: graph capture did not route all layers to rec128\n");
            return 1;
        }

        std::vector<float> first_bo(T * kNEmbd);
        for (int rep = 0; rep < 100; ++rep) {
            const bool check_parity = (rep == 0 || rep == 1 || rep == 50 || rep == 99);
            if (rep >= 2 && (rep % 10 == 0 || check_parity)) {
                const auto h_xq_rep = make_xq(kGdnMidChainMaxRows, seed);
                CK(cudaMemcpyAsync(d_xq, h_xq_rep.data(), h_xq_rep.size() * sizeof(Q81BlockHost),
                                   cudaMemcpyHostToDevice, st));
                for (float& v : h_state) v = next_rand(seed) * 0.1f;
                for (float& v : h_past) v = next_rand(seed) * 0.5f;
                CK(cudaMemcpyAsync(d_state, h_state.data(), h_state.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_past, h_past.data(), h_past.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, st));
            }
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));

            if (rep == 0) {
                CK(cudaMemcpy(first_bo.data(), d_bo1, first_bo.size() * sizeof(float), cudaMemcpyDeviceToHost));
            } else if (rep == 1) {
                std::vector<float> cur_bo(T * kNEmbd);
                CK(cudaMemcpy(cur_bo.data(), d_bo1, cur_bo.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (max_abs_diff(first_bo, cur_bo) != 0.0f) {
                    std::fprintf(stderr, "poly_gdn_mid_chain_test: CUDA Graph replay not bit-identical!\n");
                    return 1;
                }
            }
            if (check_parity) {
                run_ref(T);
                CK(cudaStreamSynchronize(st));
                verify_all_outputs(T, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas),
                                   expect_rec128_hw ? "graph128" : "graph32");
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        // 3a. Monotonic epoch replay WITHOUT cudaMemsetAsync between calls (verifies epoch-stamped flags).
        if (expect_rec128_hw) {
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            for (uint32_t ep = 1u; ep <= 16u; ++ep) {
                if (ep > 1u) {
                    const auto h_xq_ep = make_xq(kGdnMidChainMaxRows, seed);
                    CK(cudaMemcpyAsync(d_xq, h_xq_ep.data(), h_xq_ep.size() * sizeof(Q81BlockHost),
                                       cudaMemcpyHostToDevice, st));
                }
                GdnMidChainArgs args = make_args(T, d_flags, 0);
                args.epoch = ep;
                if (!gdn_mid_chain_run(args, st)) {
                    std::fprintf(stderr, "poly_gdn_mid_chain_test: monotonic epoch=%u failed\n", ep);
                    return 1;
                }
                CK(cudaStreamSynchronize(st));
                if (ep == 1u || ep == 16u) {
                    run_ref(T);
                    CK(cudaStreamSynchronize(st));
                    verify_all_outputs(T, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), "epoch128");
                }
            }

            // 3a-alt. Alternating rec128(ep=1)->rec32(ep=2)->rec128(ep=3)->rec32(ep=4) without memset.
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            for (int step = 0; step < 4; ++step) {
                const uint32_t ep = static_cast<uint32_t>(step + 1);
                const int alt_T = (step % 2 == 0) ? 6 : 4;
                const bool want128 = (alt_T >= 5);
                const auto h_xq_alt = make_xq(kGdnMidChainMaxRows, seed);
                CK(cudaMemcpyAsync(d_xq, h_xq_alt.data(), h_xq_alt.size() * sizeof(Q81BlockHost),
                                   cudaMemcpyHostToDevice, st));
                const uint64_t r32_b = gdn_mid_chain_rec32_launches_for_test();
                const uint64_t r128_b = gdn_mid_chain_rec128_launches_for_test();
                GdnMidChainArgs args = make_args(alt_T, d_flags, 0);
                args.epoch = ep;
                if (!gdn_mid_chain_run(args, st)) {
                    std::fprintf(stderr, "poly_gdn_mid_chain_test: alt epoch=%u T=%d failed\n", ep, alt_T);
                    return 1;
                }
                CK(cudaStreamSynchronize(st));
                const uint64_t d32 = gdn_mid_chain_rec32_launches_for_test() - r32_b;
                const uint64_t d128 = gdn_mid_chain_rec128_launches_for_test() - r128_b;
                if (d32 != (want128 ? 0u : 1u) || d128 != (want128 ? 1u : 0u)) {
                    std::fprintf(stderr, "poly_gdn_mid_chain_test: alt routing mismatch ep=%u T=%d\n", ep, alt_T);
                    return 1;
                }
                run_ref(alt_T);
                CK(cudaStreamSynchronize(st));
                verify_all_outputs(alt_T, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas),
                                   want128 ? "alt128" : "alt32");
            }

            // 3a-graphs. Two CUDA Graphs sharing d_flags: graph_r6 resets flags and runs rec128(ep=1);
            // graph_r4 omits memset and runs rec32(ep=2), proving alternating graph replay never hangs.
            cudaGraph_t g_r6 = nullptr, g_r4 = nullptr;
            cudaGraphExec_t e_r6 = nullptr, e_r4 = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            {
                GdnMidChainArgs a6 = make_args(6, d_flags, 0);
                a6.epoch = 1u;
                if (!gdn_mid_chain_run(a6, st)) return 1;
            }
            CK(cudaStreamEndCapture(st, &g_r6));
            CK(cudaGraphInstantiate(&e_r6, g_r6, nullptr, nullptr, 0));

            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            {
                GdnMidChainArgs a4 = make_args(4, d_flags, 0);
                a4.epoch = 2u;
                if (!gdn_mid_chain_run(a4, st)) return 1;
            }
            CK(cudaStreamEndCapture(st, &g_r4));
            CK(cudaGraphInstantiate(&e_r4, g_r4, nullptr, nullptr, 0));

            for (int rep = 0; rep < 5; ++rep) {
                const auto h_xq_g = make_xq(kGdnMidChainMaxRows, seed);
                CK(cudaMemcpyAsync(d_xq, h_xq_g.data(), h_xq_g.size() * sizeof(Q81BlockHost),
                                   cudaMemcpyHostToDevice, st));
                CK(cudaGraphLaunch(e_r6, st));
                CK(cudaStreamSynchronize(st));
                run_ref(6);
                CK(cudaStreamSynchronize(st));
                verify_all_outputs(6, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), "altg128");

                CK(cudaGraphLaunch(e_r4, st));
                CK(cudaStreamSynchronize(st));
                run_ref(4);
                CK(cudaStreamSynchronize(st));
                verify_all_outputs(4, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), "altg32");
            }
            CK(cudaGraphExecDestroy(e_r4));
            CK(cudaGraphDestroy(g_r4));
            CK(cudaGraphExecDestroy(e_r6));
            CK(cudaGraphDestroy(g_r6));
        }
    }

    // 3b. PDL CUDA Graph (producer -> gdn_mid_chain_run -> consumer) with pdl_scope()=true across 5 replays.
    {
        constexpr int T = 6;
        const size_t xq_bytes = static_cast<size_t>(T) * kNbEmbd * sizeof(Q81BlockHost);
        const int xq_u4 = static_cast<int>(xq_bytes / 16u);
        const int bo_n = T * kNEmbd;
        void* d_xq_src = nullptr;
        float* d_bo_cons = nullptr;
        CK(cudaMalloc(&d_xq_src, xq_bytes));
        CK(cudaMalloc(&d_bo_cons, static_cast<size_t>(bo_n) * sizeof(float)));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        {
            struct PdlGuard {
                bool prev;
                explicit PdlGuard(bool v) : prev(strata::kernels::pdl_scope()) {
                    strata::kernels::pdl_scope() = v;
                }
                ~PdlGuard() { strata::kernels::pdl_scope() = prev; }
            } pdl_guard(true);

            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            gdn_mid_chain_reset_launch_counts_for_test();
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            pdl_prod_xq_kernel<<<dim3(static_cast<unsigned>((xq_u4 + 255) / 256)), dim3(256u), 0, st>>>(
                static_cast<const uint4*>(d_xq_src), static_cast<uint4*>(d_xq), xq_u4, 256);
            const GdnMidChainArgs args = make_args(T, d_flags, 0);
            if (!gdn_mid_chain_run(args, st)) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: PDL graph capture launch failed\n");
                return 1;
            }
            if (expect_rec128_hw && gdn_mid_chain_rec128_launches_for_test() != 1u) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: PDL graph did not launch rec128\n");
                return 1;
            }
            strata::kernels::launch_pdl(pdl_cons_bo_kernel,
                                        dim3(static_cast<unsigned>((bo_n + 255) / 256)), dim3(256u), 0, st,
                                        static_cast<const float*>(d_bo1), d_bo_cons, bo_n);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        }

        for (int rep = 0; rep < 5; ++rep) {
            const auto h_xq_rep = make_xq(T, seed);
            CK(cudaMemcpy(d_xq_src, h_xq_rep.data(), xq_bytes, cudaMemcpyHostToDevice));
            // Poison intermediate buffers so any missing pdl_wait() barrier fails immediately.
            CK(cudaMemsetAsync(d_xq, 0x5A, xq_bytes, st));
            CK(cudaMemsetAsync(d_bo1, 0xA5, static_cast<size_t>(bo_n) * sizeof(float), st));
            CK(cudaMemsetAsync(d_bo_cons, 0x33, static_cast<size_t>(bo_n) * sizeof(float), st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));

            std::vector<float> pdl_bo(static_cast<size_t>(bo_n));
            CK(cudaMemcpy(pdl_bo.data(), d_bo_cons, static_cast<size_t>(bo_n) * sizeof(float), cudaMemcpyDeviceToHost));

            // Compare bit-for-bit against direct non-PDL execution on the exact same input.
            CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
            CK(cudaMemsetAsync(d_bo1, 0, static_cast<size_t>(bo_n) * sizeof(float), st));
            GdnMidChainArgs ref_args = make_args(T, d_flags, 0);
            ref_args.xq_in = d_xq_src;
            if (!gdn_mid_chain_run(ref_args, st)) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: non-PDL reference launch failed\n");
                return 1;
            }
            CK(cudaStreamSynchronize(st));
            std::vector<float> direct_bo(static_cast<size_t>(bo_n));
            CK(cudaMemcpy(direct_bo.data(), d_bo1, static_cast<size_t>(bo_n) * sizeof(float), cudaMemcpyDeviceToHost));

            const float diff = max_abs_diff(pdl_bo, direct_bo);
            std::printf("  [pdl_graph] rep=%d T=%d max_abs=%.2e\n", rep, T, diff);
            if (diff != 0.0f) {
                std::fprintf(stderr, "poly_gdn_mid_chain_test: PDL graph parity mismatch %.2e at rep %d\n", diff, rep);
                return 1;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaFree(d_bo_cons));
        CK(cudaFree(d_xq_src));
    }

    // 4. Fail-closed validation checks (must return false cleanly with no sticky CUDA error).
    {
        GdnMidChainArgs bad = make_args(4, d_flags, 0);
        bad.rows = 0;
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.rows = 9;
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.rows = 4;
        bad.epoch = 0u;
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.epoch = (1u << 27);
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.epoch = 1u;
        bad.grid_override = prop.multiProcessorCount + 1;
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.grid_override = 0;
        bad.xq_in = static_cast<const uint8_t*>(d_xq) + 4;
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.xq_in = d_xq;
        bad.state = d_state + 1;  // 4-byte aligned (violates 16B float4 alignment)
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.state = d_state;
        bad.qkv_out = d_qkv1 + 1;  // 4-byte aligned (violates 16B float4 alignment)
        if (gdn_mid_chain_run(bad, st)) return 1;
        bad.qkv_out = d_qkv1;
        if (cudaGetLastError() != cudaSuccess) return 1;
    }

    // 5. Atomic STRATA_CUDA_AUTOTUNE=0 rollback check (both policy helper AND live kernel routing).
    {
        cuda_detail::CudaTierDefaults d{};
        d.cuda_gdn_mid_chain = true;
        cuda_detail::set_active_cuda_tier_defaults(d);
        cuda_gdn_mid_chain_override(-1);
        cuda_detail::set_cuda_autotune_override_for_test(1);
        if (!cuda_gdn_mid_chain_enabled()) return 1;
        cuda_detail::set_cuda_autotune_override_for_test(0);
        if (cuda_gdn_mid_chain_enabled()) return 1;

        // Live dispatch with AUTOTUNE=0 and T=8 must route strictly to rec32 with full parity.
        gdn_mid_chain_reset_launch_counts_for_test();
        CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
        CK(cudaMemsetAsync(d_bo0, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        CK(cudaMemsetAsync(d_bo1, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        run_ref(8);
        if (!gdn_mid_chain_run(make_args(8, d_flags, 0), st)) return 1;
        CK(cudaStreamSynchronize(st));
        if (gdn_mid_chain_rec128_launches_for_test() != 0u || gdn_mid_chain_rec32_launches_for_test() != 1u) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: AUTOTUNE=0 did not fall back to rec32!\n");
            return 1;
        }
        verify_all_outputs(8, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), "at0_rec32");

        cuda_detail::set_cuda_autotune_override_for_test(-1);

        // Negative residency guard check: residency_verified=false at T=8 must stay on rec32.
        gdn_mid_chain_reset_launch_counts_for_test();
        CK(cudaMemsetAsync(d_flags, 0, kGdnMidChainFlagsPerLayer * sizeof(uint32_t), st));
        CK(cudaMemsetAsync(d_bo0, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        CK(cudaMemsetAsync(d_bo1, 0, kGdnMidChainMaxRows * kNEmbd * sizeof(float), st));
        run_ref(8);
        GdnMidChainArgs unverified = make_args(8, d_flags, 0);
        unverified.residency_verified = false;
        if (!gdn_mid_chain_run(unverified, st)) return 1;
        CK(cudaStreamSynchronize(st));
        if (gdn_mid_chain_rec128_launches_for_test() != 0u || gdn_mid_chain_rec32_launches_for_test() != 1u) {
            std::fprintf(stderr, "poly_gdn_mid_chain_test: residency_verified=false did not fall back to rec32!\n");
            return 1;
        }
        verify_all_outputs(8, std::min(prop.multiProcessorCount, kGdnMidChainMaxCtas), "unver_rec32");

        cuda_detail::reset_active_cuda_tier_defaults();
    }

    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_flags));
    CK(cudaFree(d_bo_yq1));
    CK(cudaFree(d_bo1));
    CK(cudaFree(d_bo0));
    CK(cudaFree(d_out_tmp));
    CK(cudaFree(d_be1));
    CK(cudaFree(d_be0));
    CK(cudaFree(d_al1));
    CK(cudaFree(d_al0));
    CK(cudaFree(d_qkv1));
    CK(cudaFree(d_qkv0));
    CK(cudaFree(d_raw1));
    CK(cudaFree(d_raw0));
    CK(cudaFree(d_ba1));
    CK(cudaFree(d_ba0));
    CK(cudaFree(d_qg1));
    CK(cudaFree(d_qg0));
    CK(cudaFree(d_yq1));
    CK(cudaFree(d_yq0));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_state));
    CK(cudaFree(d_onorm));
    CK(cudaFree(d_a));
    CK(cudaFree(d_dt));
    CK(cudaFree(d_past));
    CK(cudaFree(d_conv));
    CK(cudaFree(d_wo));
    CK(cudaFree(d_wba));
    CK(cudaFree(d_wqg));

    std::printf("poly_gdn_mid_chain_test: ALL PASS\n");
    return 0;
}
