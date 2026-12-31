// src/poly/gr_up_overlap_ada_test.cu - L1 GPU unit tests for q4_gr_up_mean_overlap_ada_kernel:
// - Full parity sweep vs legacy q4_gr_up_mean_tc_q8p_bf16 across MIXED_MODE={0,1,2} x K={32,64,96,160,256}
//   x n={1,17,127,128,129,255,1024,2999,3072} with hostile +/-30 outliers;
// - Non-2048 n_embd={32,96} and custom tight sc_ld={17,20} direct try() checks with 0x5a trailing canaries
//   and tail q8p_scales zeroing [n, sc_ld);
// - CUDA Graph ThreadLocal capture + instantiate + replay (both pre-preload fallback and post-preload overlap);
// - Extreme values (all-zero amax==0, acc~=-88/-88.5/-100/+88 __fdividef boundary) & dual-stream concurrency;
// - Policy override(0) rollback, STRATA_CUDA_AUTOTUNE=0 rollback, and fail-closed misaligned/invalid guards.

#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gr_up_overlap_ada.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct OverlapGuard {
    explicit OverlapGuard(int m) { strata::poly::q4_gr_up_overlap_ada_override(m); }
    ~OverlapGuard() { strata::poly::q4_gr_up_overlap_ada_override(-1); }
};

uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool check_canary_bytes(const uint8_t* dev_ptr, size_t n_bytes) {
    std::vector<uint8_t> h(n_bytes, 0);
    ck(cudaMemcpy(h.data(), dev_ptr, n_bytes, cudaMemcpyDeviceToHost), "d2h canary");
    for (uint8_t b : h) {
        if (b != 0x5au) return false;
    }
    return true;
}

constexpr int kH = 4;
constexpr int kNEmbd = 2048;
constexpr int kHcDim = kH * kNEmbd;
constexpr int kMaxK = 256;
constexpr int kMaxN = 3072;
constexpr size_t kCanaryBytes = 64u;

struct TestBufs {
    uint16_t* lob = nullptr;
    uint16_t* wup = nullptr;
    uint16_t* r_bf16 = nullptr;
    float* rs = nullptr;
    float* w_norm = nullptr;

    uint8_t* ref_mixed = nullptr;
    uint8_t* ref_q8p = nullptr;
    uint8_t* arm_mixed = nullptr;
    uint8_t* arm_q8p = nullptr;

    // Separate buffers with trailing 0x5a canaries for direct q4_gr_up_overlap_ada_try checks.
    uint8_t* sep_mixed = nullptr;
    uint8_t* sep_codes = nullptr;
    uint8_t* sep_scales = nullptr;

    size_t max_mixed_bytes = 0;
    size_t max_q8p_bytes = 0;
    size_t max_codes_bytes = 0;
    size_t max_scales_bytes = 0;
};

void alloc_bufs(TestBufs& b) {
    b.max_mixed_bytes = static_cast<size_t>(kMaxN) * kNEmbd * sizeof(float);
    b.max_q8p_bytes = strata::poly::prefill_q8::act_bytes(kMaxN, kNEmbd);
    b.max_codes_bytes = static_cast<size_t>(kMaxN) * kNEmbd;
    b.max_scales_bytes = static_cast<size_t>(kNEmbd / 32) *
                         static_cast<size_t>(strata::poly::prefill_q8::act_scale_ld(kMaxN)) * sizeof(float);

    ck(cudaMalloc(&b.lob, static_cast<size_t>(kMaxN) * kMaxK * sizeof(uint16_t) + 16u), "lob");
    ck(cudaMalloc(&b.wup, static_cast<size_t>(kHcDim) * kMaxK * sizeof(uint16_t) + 16u), "wup");
    ck(cudaMalloc(&b.r_bf16, static_cast<size_t>(kMaxN) * kHcDim * sizeof(uint16_t) + 16u), "r_bf16");
    ck(cudaMalloc(&b.rs, static_cast<size_t>(kMaxN) * kH * sizeof(float) + 16u), "rs");
    ck(cudaMalloc(&b.w_norm, static_cast<size_t>(kHcDim) * sizeof(float) + 16u), "w_norm");

    ck(cudaMalloc(&b.ref_mixed, b.max_mixed_bytes + kCanaryBytes), "ref_mixed");
    ck(cudaMalloc(&b.ref_q8p, b.max_q8p_bytes + kCanaryBytes), "ref_q8p");
    ck(cudaMalloc(&b.arm_mixed, b.max_mixed_bytes + kCanaryBytes), "arm_mixed");
    ck(cudaMalloc(&b.arm_q8p, b.max_q8p_bytes + kCanaryBytes), "arm_q8p");

    ck(cudaMalloc(&b.sep_mixed, b.max_mixed_bytes + kCanaryBytes), "sep_mixed");
    ck(cudaMalloc(&b.sep_codes, b.max_codes_bytes + kCanaryBytes), "sep_codes");
    ck(cudaMalloc(&b.sep_scales, b.max_scales_bytes + kCanaryBytes), "sep_scales");

    // Populate hostile +/-30 outlier inputs once (covers both normal and extreme ranges).
    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    auto gen = [&](float sd, float op, float om) {
        float v = nd(rng) * sd;
        if (op > 0.0f && ud(rng) < op) v = (ud(rng) < 0.5f ? -om : om);
        return v;
    };

    std::vector<uint16_t> h_lob(static_cast<size_t>(kMaxN) * kMaxK);
    std::vector<uint16_t> h_wup(static_cast<size_t>(kHcDim) * kMaxK);
    std::vector<uint16_t> h_r(static_cast<size_t>(kMaxN) * kHcDim);
    std::vector<float> h_rs(static_cast<size_t>(kMaxN) * kH);
    std::vector<float> h_wn(kHcDim);

    for (auto& v : h_lob) {
        const float x = gen(1.5f, 0.02f, 30.0f);
        v = host_f32_to_bf16(x / (1.0f + std::exp(-x)));
    }
    for (auto& v : h_wup) v = host_f32_to_bf16(gen(0.12f, 0.01f, 30.0f));
    for (auto& v : h_r) v = host_f32_to_bf16(gen(1.5f, 0.02f, 30.0f));
    for (auto& v : h_rs) v = 0.5f + 0.5f * ud(rng);
    for (auto& v : h_wn) v = 1.0f + 0.2f * nd(rng);

    ck(cudaMemcpy(b.lob, h_lob.data(), h_lob.size() * 2, cudaMemcpyHostToDevice), "h2d lob");
    ck(cudaMemcpy(b.wup, h_wup.data(), h_wup.size() * 2, cudaMemcpyHostToDevice), "h2d wup");
    ck(cudaMemcpy(b.r_bf16, h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice), "h2d r_bf16");
    ck(cudaMemcpy(b.rs, h_rs.data(), h_rs.size() * 4, cudaMemcpyHostToDevice), "h2d rs");
    ck(cudaMemcpy(b.w_norm, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice), "h2d w_norm");
}

void free_bufs(TestBufs& b) {
    cudaFree(b.lob);
    cudaFree(b.wup);
    cudaFree(b.r_bf16);
    cudaFree(b.rs);
    cudaFree(b.w_norm);
    cudaFree(b.ref_mixed);
    cudaFree(b.ref_q8p);
    cudaFree(b.arm_mixed);
    cudaFree(b.arm_q8p);
    cudaFree(b.sep_mixed);
    cudaFree(b.sep_codes);
    cudaFree(b.sep_scales);
}

void test_capture_before_and_after_preload(const TestBufs& b, cudaStream_t st) {
    const int n = 256;
    const int k = 64;
    const int64_t sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
    const size_t q8p_bytes = strata::poly::prefill_q8::act_bytes(n, kNEmbd);
    const size_t mix_bytes = static_cast<size_t>(n) * kNEmbd * sizeof(uint16_t);

    // 0. Compute eager legacy reference BEFORE preload (override(0) returns before touching g_optin[0]).
    ck(cudaMemsetAsync(b.ref_mixed, 0, mix_bytes, st), "zero pre-preload ref mixed");
    ck(cudaMemsetAsync(b.ref_q8p, 0, q8p_bytes, st), "zero pre-preload ref q8p");
    {
        OverlapGuard off(0);
        const bool legacy_ok = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.ref_mixed, 2, b.ref_q8p, n, kNEmbd, kH, k, st);
        ck(cudaStreamSynchronize(st), "sync pre-preload ref");
        expect(legacy_ok, "eager legacy reference launches cleanly before preload");
    }

    OverlapGuard ov(1);

    // 1. BEFORE preload: ThreadLocal capture of q4_gr_up_overlap_ada_try MUST return false (never call
    //    cudaFuncSetAttribute), and q4_gr_up_mean_tc_q8p_bf16 MUST cleanly fall back to legacy, instantiate,
    //    replay, and match eager legacy bit-exact!
    {
        ck(cudaMemsetAsync(b.arm_mixed, 0, mix_bytes, st), "zero pre-preload cap mixed");
        ck(cudaMemsetAsync(b.arm_q8p, 0, q8p_bytes, st), "zero pre-preload cap q8p");
        ck(cudaStreamSynchronize(st), "sync zero pre-preload cap");

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cap pre-preload");
        int8_t* codes = reinterpret_cast<int8_t*>(b.arm_q8p);
        float* scales = strata::poly::prefill_q8::act_scales(b.arm_q8p, n, kNEmbd);
        const bool direct_ok = strata::poly::q4_gr_up_overlap_ada_try(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.arm_mixed, codes, scales, sc_ld, n, kNEmbd, k, 2, st);
        const bool fallback_ok = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.arm_mixed, 2, b.arm_q8p, n, kNEmbd, kH, k, st);
        ck(cudaStreamEndCapture(st, &g), "end cap pre-preload");
        expect(!direct_ok, "overlap_try returns false inside ThreadLocal capture before preload");
        expect(fallback_ok, "q4_gr_up_mean_tc_q8p_bf16 falls back cleanly during ThreadLocal capture before preload");
        ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate pre-preload fallback graph");
        ck(cudaGraphLaunch(exec, st), "launch pre-preload fallback graph");
        ck(cudaStreamSynchronize(st), "sync pre-preload fallback graph");

        std::vector<uint8_t> hm0(mix_bytes), hm1(mix_bytes), hq0(q8p_bytes), hq1(q8p_bytes);
        ck(cudaMemcpy(hm0.data(), b.ref_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h pre hm0");
        ck(cudaMemcpy(hm1.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h pre hm1");
        ck(cudaMemcpy(hq0.data(), b.ref_q8p, q8p_bytes, cudaMemcpyDeviceToHost), "d2h pre hq0");
        ck(cudaMemcpy(hq1.data(), b.arm_q8p, q8p_bytes, cudaMemcpyDeviceToHost), "d2h pre hq1");
        expect(std::memcmp(hm0.data(), hm1.data(), mix_bytes) == 0 &&
                   std::memcmp(hq0.data(), hq1.data(), q8p_bytes) == 0,
               "pre-preload fallback ThreadLocal graph replay is 0-ULP bit-exact vs eager legacy");
        ck(cudaGraphExecDestroy(exec), "destroy pre-preload exec");
        ck(cudaGraphDestroy(g), "destroy pre-preload graph");
    }

    // 2. Call preload(0), then ThreadLocal capture & replay q4_gr_up_overlap_ada_try: MUST return true and match eager!
    strata::poly::q4_gr_up_overlap_ada_preload(0);
    ck(cudaMemsetAsync(b.ref_mixed, 0, mix_bytes, st), "zero eager mixed");
    ck(cudaMemsetAsync(b.ref_q8p, 0, q8p_bytes, st), "zero eager q8p");
    ck(cudaMemsetAsync(b.arm_mixed, 0, mix_bytes, st), "zero graph mixed");
    ck(cudaMemsetAsync(b.arm_q8p, 0, q8p_bytes, st), "zero graph q8p");

    int8_t* ref_c = reinterpret_cast<int8_t*>(b.ref_q8p);
    float* ref_s = strata::poly::prefill_q8::act_scales(b.ref_q8p, n, kNEmbd);
    const bool eager_ok = strata::poly::q4_gr_up_overlap_ada_try(
        b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.ref_mixed, ref_c, ref_s, sc_ld, n, kNEmbd, k, 2, st);
    ck(cudaStreamSynchronize(st), "sync eager");
    expect(eager_ok, "overlap_try launches eagerly after preload");

    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    int8_t* arm_c = reinterpret_cast<int8_t*>(b.arm_q8p);
    float* arm_s = strata::poly::prefill_q8::act_scales(b.arm_q8p, n, kNEmbd);
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cap post-preload");
    const bool cap_ok = strata::poly::q4_gr_up_overlap_ada_try(
        b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.arm_mixed, arm_c, arm_s, sc_ld, n, kNEmbd, k, 2, st);
    ck(cudaStreamEndCapture(st, &g), "end cap post-preload");
    expect(cap_ok, "overlap_try captures cleanly in ThreadLocal CUDA Graph after preload");
    ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate post-preload graph");
    ck(cudaGraphLaunch(exec, st), "launch post-preload graph");
    ck(cudaStreamSynchronize(st), "sync post-preload graph");

    std::vector<uint8_t> hm0(mix_bytes), hm1(mix_bytes), hq0(q8p_bytes), hq1(q8p_bytes);
    ck(cudaMemcpy(hm0.data(), b.ref_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h hm0");
    ck(cudaMemcpy(hm1.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h hm1");
    ck(cudaMemcpy(hq0.data(), b.ref_q8p, q8p_bytes, cudaMemcpyDeviceToHost), "d2h hq0");
    ck(cudaMemcpy(hq1.data(), b.arm_q8p, q8p_bytes, cudaMemcpyDeviceToHost), "d2h hq1");
    expect(std::memcmp(hm0.data(), hm1.data(), mix_bytes) == 0 && std::memcmp(hq0.data(), hq1.data(), q8p_bytes) == 0,
           "post-preload ThreadLocal CUDA Graph replay is 0-ULP bit-exact vs eager overlap launch");

    ck(cudaGraphExecDestroy(exec), "destroy exec");
    ck(cudaGraphDestroy(g), "destroy graph");
}

void test_policy_and_fail_closed_guards(const TestBufs& b, cudaStream_t st) {
    // 1. Policy override & STRATA_CUDA_AUTOTUNE=0 atomic rollback.
    {
        strata::poly::cuda_detail::CudaTierDefaults d{};
        d.cuda_gr_up_mbarrier_overlap = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d);
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(1);
        strata::poly::q4_gr_up_overlap_ada_override(-1);
        expect(strata::poly::q4_gr_up_overlap_ada_enabled(), "enabled when tier default true + autotune=1");

        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
        expect(!strata::poly::q4_gr_up_overlap_ada_enabled(), "atomic rollback when STRATA_CUDA_AUTOTUNE=0");

        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(1);
        strata::poly::q4_gr_up_overlap_ada_override(0);
        expect(!strata::poly::q4_gr_up_overlap_ada_enabled(), "override(0) forces OFF");

        strata::poly::q4_gr_up_overlap_ada_override(1);
        expect(strata::poly::q4_gr_up_overlap_ada_enabled(), "override(1) forces ON");

        strata::poly::q4_gr_up_overlap_ada_override(-1);
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        expect(!strata::poly::q4_gr_up_overlap_ada_enabled(), "baseline active defaults keep overlap OFF");
    }

    // 2. Fail-closed misaligned pointers and invalid shapes return false without launching or setting CUDA error.
    {
        OverlapGuard ov(1);
        const int n = 128, k = 32;
        const int64_t sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
        int8_t* c = reinterpret_cast<int8_t*>(b.sep_codes);
        float* s = reinterpret_cast<float*>(b.sep_scales);
        void* m = b.sep_mixed;

        auto call = [&](const uint16_t* lo, const uint16_t* wup, const uint16_t* r, const float* rs, const float* wn,
                        void* mx, int8_t* co, float* sc, int64_t ld, int nn, int ne, int kk, int mm) {
            return strata::poly::q4_gr_up_overlap_ada_try(lo, wup, r, rs, wn, mx, co, sc, ld, nn, ne, kk, mm, st);
        };

        // Misaligned inputs/outputs
        expect(!call(b.lob + 2, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 2), "reject lo +4B");
        expect(!call(b.lob, b.wup + 2, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 2), "reject wup +4B");
        expect(!call(b.lob, b.wup, b.r_bf16 + 2, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 2), "reject r +4B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs + 1, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 2), "reject rs +4B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm + 1, m, c, s, sc_ld, n, kNEmbd, k, 2), "reject w_norm +4B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c + 4, s, sc_ld, n, kNEmbd, k, 2), "reject codes +4B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, reinterpret_cast<float*>(b.sep_scales + 2), sc_ld, n,
                     kNEmbd, k, 2),
               "reject scales +2B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.sep_mixed + 4, c, s, sc_ld, n, kNEmbd, k, 1),
               "reject fp32 mixed +4B");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.sep_mixed + 2, c, s, sc_ld, n, kNEmbd, k, 2),
               "reject bf16 mixed +2B");
        // Invalid shapes / nullptrs
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, nullptr, c, s, sc_ld, n, kNEmbd, k, 1),
               "reject null mixed for mode 1");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, nullptr, c, s, sc_ld, n, kNEmbd, k, 2),
               "reject null mixed for mode 2");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, 0, kNEmbd, k, 2), "reject n=0");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, 2040, k, 2), "reject n_embd%32!=0");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, 48, 2), "reject k%32!=0");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 3), "reject mode=3");
        expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, n - 1, n, kNEmbd, k, 2), "reject sc_ld < n");
        expect(cudaGetLastError() == cudaSuccess, "no sticky CUDA error after fail-closed rejections");

        // override(0) causes direct try() to return false
        {
            OverlapGuard off(0);
            expect(!call(b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, m, c, s, sc_ld, n, kNEmbd, k, 2),
                   "override(0) disables direct try()");
        }
    }
}

void run_parity_case(const TestBufs& b, int mixed_mode, int k, int n, cudaStream_t st, int n_embd = kNEmbd) {
    const int64_t sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
    const size_t n_mix = static_cast<size_t>(n) * n_embd;
    const size_t mix_bytes = (mixed_mode == 1) ? (n_mix * sizeof(float))
                           : (mixed_mode == 2) ? (n_mix * sizeof(uint16_t))
                                               : 0u;
    const size_t q8p_bytes = strata::poly::prefill_q8::act_bytes(n, n_embd);
    const size_t codes_bytes = n_mix;
    const size_t n_scales = static_cast<size_t>(n_embd / 32) * static_cast<size_t>(sc_ld);
    const size_t scales_bytes = n_scales * sizeof(float);

    // Pre-fill outputs + 64B trailing canaries with 0x5a (and non-zero sentinel on scale tail!).
    ck(cudaMemsetAsync(b.ref_mixed, 0x5a, mix_bytes + kCanaryBytes, st), "fill ref_mixed");
    ck(cudaMemsetAsync(b.ref_q8p, 0x5a, q8p_bytes + kCanaryBytes, st), "fill ref_q8p");
    ck(cudaMemsetAsync(b.arm_mixed, 0x5a, mix_bytes + kCanaryBytes, st), "fill arm_mixed");
    ck(cudaMemsetAsync(b.arm_q8p, 0x5a, q8p_bytes + kCanaryBytes, st), "fill arm_q8p");

    // Reference: legacy q4_gr_up_mean_tc_q8p_bf16 with overlap forced OFF.
    bool ok_ref = false;
    {
        OverlapGuard off(0);
        ok_ref = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, mixed_mode == 0 ? nullptr : static_cast<void*>(b.ref_mixed),
            mixed_mode, b.ref_q8p, n, n_embd, kH, k, st);
    }
    // Candidate: public q4_gr_up_mean_tc_q8p_bf16 with overlap forced ON.
    bool ok_arm = false;
    {
        OverlapGuard on(1);
        ok_arm = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, mixed_mode == 0 ? nullptr : static_cast<void*>(b.arm_mixed),
            mixed_mode, b.arm_q8p, n, n_embd, kH, k, st);
    }
    // Also exercise direct q4_gr_up_overlap_ada_try with independent codes + scales buffers and 0x5a canaries!
    ck(cudaMemsetAsync(b.sep_mixed, 0x5a, mix_bytes + kCanaryBytes, st), "fill sep_mixed");
    ck(cudaMemsetAsync(b.sep_codes, 0x5a, codes_bytes + kCanaryBytes, st), "fill sep_codes");
    ck(cudaMemsetAsync(b.sep_scales, 0x5a, scales_bytes + kCanaryBytes, st), "fill sep_scales");
    bool ok_sep = false;
    {
        OverlapGuard on(1);
        ok_sep = strata::poly::q4_gr_up_overlap_ada_try(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, static_cast<void*>(b.sep_mixed),
            reinterpret_cast<int8_t*>(b.sep_codes), reinterpret_cast<float*>(b.sep_scales),
            sc_ld, n, n_embd, k, mixed_mode, st);
    }
    ck(cudaStreamSynchronize(st), "sync parity");
    expect(ok_ref && ok_arm && ok_sep, "both legacy and overlap kernels launch cleanly");

    // Trailing 0x5a canary checks on mixed, q8p_codes, and q8p_scales (and untouched mixed when MIXED_MODE==0).
    expect(check_canary_bytes(b.arm_mixed + mix_bytes, kCanaryBytes), "arm_mixed trailing 0x5a canary intact");
    expect(check_canary_bytes(b.arm_q8p + q8p_bytes, kCanaryBytes), "arm_q8p trailing 0x5a canary intact");
    expect(check_canary_bytes(b.sep_mixed + mix_bytes, kCanaryBytes), "sep_mixed trailing 0x5a canary intact");
    expect(check_canary_bytes(b.sep_codes + codes_bytes, kCanaryBytes), "sep_codes trailing 0x5a canary intact");
    expect(check_canary_bytes(b.sep_scales + scales_bytes, kCanaryBytes), "sep_scales trailing 0x5a canary intact");

    // Compare mixed (MIXED_MODE=1 FP32 or MIXED_MODE=2 BF16).
    double mix_rel_l2 = 0.0;
    int bad = 0;
    if (mixed_mode == 1) {
        std::vector<float> rm(n_mix), am(n_mix), sm(n_mix);
        ck(cudaMemcpy(rm.data(), b.ref_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h rm f32");
        ck(cudaMemcpy(am.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h am f32");
        ck(cudaMemcpy(sm.data(), b.sep_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h sm f32");
        expect(std::memcmp(am.data(), sm.data(), mix_bytes) == 0, "direct try() matches public dispatch bit-exact (mode 1)");
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < n_mix; ++i) {
            if (!std::isfinite(am[i])) ++bad;
            const double d = double(am[i]) - double(rm[i]);
            d2 += d * d;
            r2 += double(rm[i]) * double(rm[i]);
        }
        mix_rel_l2 = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
    } else if (mixed_mode == 2) {
        std::vector<uint16_t> rm(n_mix), am(n_mix), sm(n_mix);
        ck(cudaMemcpy(rm.data(), b.ref_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h rm bf16");
        ck(cudaMemcpy(am.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h am bf16");
        ck(cudaMemcpy(sm.data(), b.sep_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h sm bf16");
        expect(std::memcmp(am.data(), sm.data(), mix_bytes) == 0, "direct try() matches public dispatch bit-exact (mode 2)");
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < n_mix; ++i) {
            const float rv = host_bf16_to_f32(rm[i]);
            const float av = host_bf16_to_f32(am[i]);
            if (!std::isfinite(av)) ++bad;
            const double d = double(av) - double(rv);
            d2 += d * d;
            r2 += double(rv) * double(rv);
        }
        mix_rel_l2 = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
    }

    // Compare dequantized Q8_0 planes AND verify exact zero-padding on scale tail [n, sc_ld).
    std::vector<int8_t> rc(codes_bytes), ac(codes_bytes), sc_sep(codes_bytes);
    std::vector<float> rs_h(n_scales), as_h(n_scales), ss_sep(n_scales);
    ck(cudaMemcpy(rc.data(), b.ref_q8p, codes_bytes, cudaMemcpyDeviceToHost), "d2h rc");
    ck(cudaMemcpy(ac.data(), b.arm_q8p, codes_bytes, cudaMemcpyDeviceToHost), "d2h ac");
    ck(cudaMemcpy(sc_sep.data(), b.sep_codes, codes_bytes, cudaMemcpyDeviceToHost), "d2h sep_c");
    ck(cudaMemcpy(rs_h.data(), strata::poly::prefill_q8::act_scales(b.ref_q8p, n, n_embd), scales_bytes,
                  cudaMemcpyDeviceToHost), "d2h rs");
    ck(cudaMemcpy(as_h.data(), strata::poly::prefill_q8::act_scales(b.arm_q8p, n, n_embd), scales_bytes,
                  cudaMemcpyDeviceToHost), "d2h as");
    ck(cudaMemcpy(ss_sep.data(), b.sep_scales, scales_bytes, cudaMemcpyDeviceToHost), "d2h sep_s");

    expect(std::memcmp(ac.data(), sc_sep.data(), codes_bytes) == 0 &&
               std::memcmp(as_h.data(), ss_sep.data(), scales_bytes) == 0,
           "direct try() Q8_0 codes+scales match public dispatch bit-exact");

    bool tail_zero_ok = true;
    for (int kb = 0; kb < n_embd / 32; ++kb) {
        for (int64_t t = n; t < sc_ld; ++t) {
            const float sv = as_h[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
            if (sv != 0.0f) tail_zero_ok = false;
        }
    }
    expect(tail_zero_ok, "q8p_scales tail rows [n, sc_ld) are strictly zeroed");

    double qd2 = 0.0, qr2 = 0.0;
    int max_code_diff = 0;
    for (int t = 0; t < n; ++t) {
        for (int kb = 0; kb < n_embd / 32; ++kb) {
            const float sr = rs_h[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
            const float sa = as_h[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
            if (!std::isfinite(sa)) ++bad;
            for (int j = 0; j < 32; ++j) {
                const size_t idx = static_cast<size_t>(t) * n_embd + kb * 32 + j;
                const int dc = std::abs(static_cast<int>(ac[idx]) - static_cast<int>(rc[idx]));
                if (dc > max_code_diff) max_code_diff = dc;
                const double vr = double(rc[idx]) * sr;
                const double va = double(ac[idx]) * sa;
                qd2 += (va - vr) * (va - vr);
                qr2 += vr * vr;
            }
        }
    }
    const double q8_rel_l2 = qr2 > 0.0 ? std::sqrt(qd2 / qr2) : 0.0;
    // SFU sigmoid (__fdividef(1, 1 + __expf(-x))) agrees with FP32 expf to ~3e-8 rel_l2; a single element landing
    // within 1 ULP of a BF16 (mode=2, n=17 -> ~1.7e-5 mix_rel_l2) or Q8_0 half-integer rounding boundary on a +/-30
    // outlier block can flip by +/-1 LSB (~7.5e-5 q8_rel_l2 at n=127), so assert mix_rel_l2 <= 5e-5,
    // max_code_diff <= 1, and q8_rel_l2 <= 2e-4.
    if (bad != 0 || mix_rel_l2 > 5e-5 || max_code_diff > 1 || q8_rel_l2 > 2e-4) {
        std::printf("[gr_up_overlap_ada] FAIL n_embd=%d mode=%d K=%d n=%d: mix_rel_l2=%.3e q8_rel_l2=%.3e max_dc=%d bad=%d\n",
                    n_embd, mixed_mode, k, n, mix_rel_l2, q8_rel_l2, max_code_diff, bad);
    }
    expect(bad == 0 && mix_rel_l2 <= 5e-5 && max_code_diff <= 1 && q8_rel_l2 <= 2e-4,
           "overlap parity within 5e-5 mix / 1-LSB & 2e-4 q8 rel_l2 with 0 NaN/Inf on hostile +/-30 outliers");
}

void test_non_2048_and_custom_sc_ld(const TestBufs& b, cudaStream_t st) {
    // 1. Non-2048 n_embd = {32, 96} across MIXED_MODE = {0, 1, 2}, odd/even K = {32, 96}, tail n = {1, 17, 129}.
    const int n_embds[] = {32, 96};
    const int modes[] = {0, 1, 2};
    const int ks[] = {32, 96};
    const int ns[] = {1, 17, 129};
    for (int ne : n_embds) {
        for (int mode : modes) {
            for (int k : ks) {
                for (int n : ns) {
                    run_parity_case(b, mode, k, n, st, ne);
                }
            }
        }
    }

    // 2. Direct try() with non-128-multiple n = 17 and custom tight sc_ld = {17, 20}:
    //    verify exact trailing 0x5a canary right at (n_embd/32)*sc_ld*4, strict [n, sc_ld) zeroing,
    //    and bit-exact [0, n) scale/code/mixed agreement vs standard sc_ld = act_scale_ld(17).
    const int n = 17;
    const int k = 96;
    const int ne = kNEmbd;
    const int64_t ref_sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
    const size_t codes_bytes = static_cast<size_t>(n) * ne;
    const size_t mix_bytes = codes_bytes * sizeof(uint16_t);
    const size_t ref_scales_cnt = static_cast<size_t>(ne / 32) * static_cast<size_t>(ref_sc_ld);

    OverlapGuard on(1);
    ck(cudaMemsetAsync(b.arm_mixed, 0x5a, mix_bytes + kCanaryBytes, st), "fill custom ref mixed");
    ck(cudaMemsetAsync(b.arm_q8p, 0x5a, strata::poly::prefill_q8::act_bytes(n, ne) + kCanaryBytes, st),
       "fill custom ref q8p");
    const bool ok_ref = strata::poly::q4_gr_up_overlap_ada_try(
        b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.arm_mixed, reinterpret_cast<int8_t*>(b.arm_q8p),
        strata::poly::prefill_q8::act_scales(b.arm_q8p, n, ne), ref_sc_ld, n, ne, k, 2, st);
    ck(cudaStreamSynchronize(st), "sync custom sc_ld ref");
    expect(ok_ref, "custom sc_ld reference try() launches cleanly");

    std::vector<uint8_t> ref_m(mix_bytes), ref_c(codes_bytes);
    std::vector<float> ref_s(ref_scales_cnt);
    ck(cudaMemcpy(ref_m.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h custom ref m");
    ck(cudaMemcpy(ref_c.data(), b.arm_q8p, codes_bytes, cudaMemcpyDeviceToHost), "d2h custom ref c");
    ck(cudaMemcpy(ref_s.data(), strata::poly::prefill_q8::act_scales(b.arm_q8p, n, ne),
                  ref_scales_cnt * sizeof(float), cudaMemcpyDeviceToHost), "d2h custom ref s");

    const int64_t custom_lds[] = {17, 20};
    for (int64_t sc_ld : custom_lds) {
        const size_t n_sc = static_cast<size_t>(ne / 32) * static_cast<size_t>(sc_ld);
        const size_t sc_bytes = n_sc * sizeof(float);
        ck(cudaMemsetAsync(b.sep_mixed, 0x5a, mix_bytes + kCanaryBytes, st), "fill custom mixed");
        ck(cudaMemsetAsync(b.sep_codes, 0x5a, codes_bytes + kCanaryBytes, st), "fill custom codes");
        ck(cudaMemsetAsync(b.sep_scales, 0x5a, sc_bytes + kCanaryBytes, st), "fill custom scales");

        const bool ok = strata::poly::q4_gr_up_overlap_ada_try(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.sep_mixed, reinterpret_cast<int8_t*>(b.sep_codes),
            reinterpret_cast<float*>(b.sep_scales), sc_ld, n, ne, k, 2, st);
        ck(cudaStreamSynchronize(st), "sync custom sc_ld");
        expect(ok, "direct try() accepts tight non-128-multiple sc_ld");
        expect(check_canary_bytes(b.sep_mixed + mix_bytes, kCanaryBytes), "custom sc_ld mixed canary intact");
        expect(check_canary_bytes(b.sep_codes + codes_bytes, kCanaryBytes), "custom sc_ld codes canary intact");
        expect(check_canary_bytes(b.sep_scales + sc_bytes, kCanaryBytes), "custom sc_ld scales canary intact");

        std::vector<uint8_t> gm(mix_bytes), gc(codes_bytes);
        std::vector<float> gs(n_sc);
        ck(cudaMemcpy(gm.data(), b.sep_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h custom m");
        ck(cudaMemcpy(gc.data(), b.sep_codes, codes_bytes, cudaMemcpyDeviceToHost), "d2h custom c");
        ck(cudaMemcpy(gs.data(), b.sep_scales, sc_bytes, cudaMemcpyDeviceToHost), "d2h custom s");
        expect(std::memcmp(gm.data(), ref_m.data(), mix_bytes) == 0 &&
                   std::memcmp(gc.data(), ref_c.data(), codes_bytes) == 0,
               "custom sc_ld mixed+codes match standard sc_ld bit-exact");

        bool sc_ok = true;
        for (int kb = 0; kb < ne / 32; ++kb) {
            for (int64_t t = 0; t < sc_ld; ++t) {
                const float v = gs[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
                const float exp_v = (t < n)
                    ? ref_s[static_cast<size_t>(kb) * static_cast<size_t>(ref_sc_ld) + static_cast<size_t>(t)]
                    : 0.0f;
                if (v != exp_v) sc_ok = false;
            }
        }
        expect(sc_ok, "custom sc_ld scales match [0,n) bit-exact and zero [n,sc_ld) strictly");
    }
}

void test_extreme_values_and_dual_stream(const TestBufs& b, cudaStream_t st) {
    // 1. All-zero input (amax == 0) + extreme gate logits acc in {-88.0, -88.5, -100.0, +88.0} (__fdividef boundary).
    {
        const int n = 129;
        const int ne = 64;
        const int k = 32;
        const int64_t sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
        const size_t n_mix = static_cast<size_t>(n) * ne;
        const size_t q8p_bytes = strata::poly::prefill_q8::act_bytes(n, ne);
        const size_t n_scales = static_cast<size_t>(ne / 32) * static_cast<size_t>(sc_ld);

        uint16_t* d_lo = nullptr;
        uint16_t* d_wup = nullptr;
        uint16_t* d_r = nullptr;
        float* d_rs = nullptr;
        float* d_wn = nullptr;
        uint8_t* d_ref_m = nullptr;
        uint8_t* d_ref_q = nullptr;
        uint8_t* d_arm_m = nullptr;
        uint8_t* d_arm_q = nullptr;

        ck(cudaMalloc(&d_lo, static_cast<size_t>(n) * k * sizeof(uint16_t)), "ext lo");
        ck(cudaMalloc(&d_wup, static_cast<size_t>(kH * ne) * k * sizeof(uint16_t)), "ext wup");
        ck(cudaMalloc(&d_r, static_cast<size_t>(n) * kH * ne * sizeof(uint16_t)), "ext r");
        ck(cudaMalloc(&d_rs, static_cast<size_t>(n) * kH * sizeof(float)), "ext rs");
        ck(cudaMalloc(&d_wn, static_cast<size_t>(kH * ne) * sizeof(float)), "ext wn");
        ck(cudaMalloc(&d_ref_m, n_mix * sizeof(float) + kCanaryBytes), "ext ref_m");
        ck(cudaMalloc(&d_ref_q, q8p_bytes + kCanaryBytes), "ext ref_q");
        ck(cudaMalloc(&d_arm_m, n_mix * sizeof(float) + kCanaryBytes), "ext arm_m");
        ck(cudaMalloc(&d_arm_q, q8p_bytes + kCanaryBytes), "ext arm_q");

        std::vector<float> h_ones_rs(static_cast<size_t>(n) * kH, 1.0f);
        std::vector<float> h_ones_wn(static_cast<size_t>(kH * ne), 1.0f);
        ck(cudaMemcpy(d_rs, h_ones_rs.data(), h_ones_rs.size() * 4, cudaMemcpyHostToDevice), "ext h2d rs");
        ck(cudaMemcpy(d_wn, h_ones_wn.data(), h_ones_wn.size() * 4, cudaMemcpyHostToDevice), "ext h2d wn");

        // Sub-test 1a: all-zero input (amax == 0) across MIXED_MODE={0,1,2}.
        ck(cudaMemsetAsync(d_lo, 0, static_cast<size_t>(n) * k * sizeof(uint16_t), st), "zero ext lo");
        ck(cudaMemsetAsync(d_wup, 0, static_cast<size_t>(kH * ne) * k * sizeof(uint16_t), st), "zero ext wup");
        ck(cudaMemsetAsync(d_r, 0, static_cast<size_t>(n) * kH * ne * sizeof(uint16_t), st), "zero ext r");
        for (int mode = 0; mode <= 2; ++mode) {
            const size_t mix_bytes = (mode == 1) ? (n_mix * sizeof(float))
                                   : (mode == 2) ? (n_mix * sizeof(uint16_t))
                                                 : 0u;
            ck(cudaMemsetAsync(d_arm_m, 0x5a, mix_bytes + kCanaryBytes, st), "fill zero arm_m");
            ck(cudaMemsetAsync(d_arm_q, 0x5a, q8p_bytes + kCanaryBytes, st), "fill zero arm_q");
            bool ok = false;
            {
                OverlapGuard on(1);
                ok = strata::poly::q4_gr_up_overlap_ada_try(
                    d_lo, d_wup, d_r, d_rs, d_wn, d_arm_m, reinterpret_cast<int8_t*>(d_arm_q),
                    strata::poly::prefill_q8::act_scales(d_arm_q, n, ne), sc_ld, n, ne, k, mode, st);
            }
            ck(cudaStreamSynchronize(st), "sync zero input");
            expect(ok, "all-zero input launches cleanly");
            expect(check_canary_bytes(d_arm_m + mix_bytes, kCanaryBytes), "all-zero mixed canary intact");
            expect(check_canary_bytes(d_arm_q + q8p_bytes, kCanaryBytes), "all-zero q8p canary intact");

            bool all_zero = true;
            if (mode == 1) {
                std::vector<float> hm(n_mix);
                ck(cudaMemcpy(hm.data(), d_arm_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h zero m1");
                for (float v : hm) {
                    if (v != 0.0f || !std::isfinite(v)) all_zero = false;
                }
            } else if (mode == 2) {
                std::vector<uint16_t> hm(n_mix);
                ck(cudaMemcpy(hm.data(), d_arm_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h zero m2");
                for (uint16_t v : hm) {
                    if (host_bf16_to_f32(v) != 0.0f) all_zero = false;
                }
            }
            std::vector<int8_t> hc(n_mix);
            std::vector<float> hs(n_scales);
            ck(cudaMemcpy(hc.data(), d_arm_q, n_mix, cudaMemcpyDeviceToHost), "d2h zero c");
            ck(cudaMemcpy(hs.data(), strata::poly::prefill_q8::act_scales(d_arm_q, n, ne),
                          n_scales * sizeof(float), cudaMemcpyDeviceToHost), "d2h zero s");
            for (int8_t c : hc) {
                if (c != 0) all_zero = false;
            }
            for (float s : hs) {
                if (s != 0.0f || !std::isfinite(s)) all_zero = false;
            }
            expect(all_zero, "all-zero input (amax==0) produces exact zero mixed/codes/scales with 0 NaN/Inf");
        }

        // Sub-test 1b: extreme gate logits acc in {-88.0, -88.5, -100.0, +88.0} at __fdividef / __expf boundary.
        // K = 32, lo = +1.0f everywhere -> exact BF16 dot products:
        //   d%4==0: 32 * -2.75f     = -88.0f  (expf(88.0)  ~ 1.65e38 < FLT_MAX)
        //   d%4==1: 32 * -2.765625f = -88.5f  (expf(88.5)  ~ 2.72e38 near FLT_MAX)
        //   d%4==2: 32 * -3.125f    = -100.0f (expf(100.0) = +inf -> 1/(1+inf) = 0, no NaN!)
        //   d%4==3: 32 * +2.75f     = +88.0f  (sigmoid(+88) = 1.0f)
        std::vector<uint16_t> h_lo(static_cast<size_t>(n) * k, host_f32_to_bf16(1.0f));
        std::vector<uint16_t> h_wup(static_cast<size_t>(kH * ne) * k);
        const float w_vals[4] = {-2.75f, -2.765625f, -3.125f, +2.75f};
        for (int row = 0; row < kH * ne; ++row) {
            const uint16_t wb = host_f32_to_bf16(w_vals[row & 3]);
            for (int kk = 0; kk < k; ++kk) h_wup[static_cast<size_t>(row) * k + kk] = wb;
        }
        std::vector<uint16_t> h_r(static_cast<size_t>(n) * kH * ne);
        for (size_t i = 0; i < h_r.size(); ++i) {
            const float v = ((i & 1u) ? -1.5f : 1.75f) + 0.25f * static_cast<float>(i % 5u);
            h_r[i] = host_f32_to_bf16(v);
        }
        ck(cudaMemcpy(d_lo, h_lo.data(), h_lo.size() * 2, cudaMemcpyHostToDevice), "ext logit lo");
        ck(cudaMemcpy(d_wup, h_wup.data(), h_wup.size() * 2, cudaMemcpyHostToDevice), "ext logit wup");
        ck(cudaMemcpy(d_r, h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice), "ext logit r");

        for (int mode = 0; mode <= 2; ++mode) {
            const size_t mix_bytes = (mode == 1) ? (n_mix * sizeof(float))
                                   : (mode == 2) ? (n_mix * sizeof(uint16_t))
                                                 : 0u;
            bool ok_ref = false, ok_arm = false;
            {
                OverlapGuard off(0);
                ok_ref = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
                    d_lo, d_wup, d_r, d_rs, d_wn, mode == 0 ? nullptr : static_cast<void*>(d_ref_m),
                    mode, d_ref_q, n, ne, kH, k, st);
            }
            {
                OverlapGuard on(1);
                ok_arm = strata::poly::q4_gr_up_mean_tc_q8p_bf16(
                    d_lo, d_wup, d_r, d_rs, d_wn, mode == 0 ? nullptr : static_cast<void*>(d_arm_m),
                    mode, d_arm_q, n, ne, kH, k, st);
            }
            ck(cudaStreamSynchronize(st), "sync extreme logits");
            expect(ok_ref && ok_arm, "extreme-logit legacy and overlap kernels launch cleanly");

            int bad = 0;
            double max_mix_err = 0.0;
            if (mode == 1) {
                std::vector<float> rm(n_mix), am(n_mix);
                ck(cudaMemcpy(rm.data(), d_ref_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h ext rm1");
                ck(cudaMemcpy(am.data(), d_arm_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h ext am1");
                for (size_t i = 0; i < n_mix; ++i) {
                    if (!std::isfinite(am[i])) ++bad;
                    max_mix_err = std::max(max_mix_err, std::abs(double(am[i]) - double(rm[i])));
                }
            } else if (mode == 2) {
                std::vector<uint16_t> rm(n_mix), am(n_mix);
                ck(cudaMemcpy(rm.data(), d_ref_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h ext rm2");
                ck(cudaMemcpy(am.data(), d_arm_m, mix_bytes, cudaMemcpyDeviceToHost), "d2h ext am2");
                for (size_t i = 0; i < n_mix; ++i) {
                    const float rv = host_bf16_to_f32(rm[i]);
                    const float av = host_bf16_to_f32(am[i]);
                    if (!std::isfinite(av)) ++bad;
                    max_mix_err = std::max(max_mix_err, std::abs(double(av) - double(rv)));
                }
            }
            std::vector<int8_t> rc(n_mix), ac(n_mix);
            std::vector<float> rs_h(n_scales), as_h(n_scales);
            ck(cudaMemcpy(rc.data(), d_ref_q, n_mix, cudaMemcpyDeviceToHost), "d2h ext rc");
            ck(cudaMemcpy(ac.data(), d_arm_q, n_mix, cudaMemcpyDeviceToHost), "d2h ext ac");
            ck(cudaMemcpy(rs_h.data(), strata::poly::prefill_q8::act_scales(d_ref_q, n, ne),
                          n_scales * sizeof(float), cudaMemcpyDeviceToHost), "d2h ext rs");
            ck(cudaMemcpy(as_h.data(), strata::poly::prefill_q8::act_scales(d_arm_q, n, ne),
                          n_scales * sizeof(float), cudaMemcpyDeviceToHost), "d2h ext as");
            double qd2 = 0.0, qr2 = 0.0;
            for (int t = 0; t < n; ++t) {
                for (int kb = 0; kb < ne / 32; ++kb) {
                    const float sr = rs_h[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
                    const float sa = as_h[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)];
                    if (!std::isfinite(sa)) ++bad;
                    for (int j = 0; j < 32; ++j) {
                        const size_t idx = static_cast<size_t>(t) * ne + kb * 32 + j;
                        const double vr = double(rc[idx]) * sr;
                        const double va = double(ac[idx]) * sa;
                        qd2 += (va - vr) * (va - vr);
                        qr2 += vr * vr;
                    }
                }
            }
            const double q8_rel_l2 = qr2 > 0.0 ? std::sqrt(qd2 / qr2) : 0.0;
            expect(bad == 0 && max_mix_err <= 1e-5 && q8_rel_l2 <= 5e-5,
                   "extreme gate logits (-88/-88.5/-100/+88) produce 0 NaN/Inf and match legacy");
        }

        cudaFree(d_lo);
        cudaFree(d_wup);
        cudaFree(d_r);
        cudaFree(d_rs);
        cudaFree(d_wn);
        cudaFree(d_ref_m);
        cudaFree(d_ref_q);
        cudaFree(d_arm_m);
        cudaFree(d_arm_q);
    }

    // 2. Dual-stream concurrent launches on two non-blocking streams match single-stream reference 0-ULP bit-exact.
    {
        const int n = 512;
        const int k = 160;
        const int64_t sc_ld = strata::poly::prefill_q8::act_scale_ld(n);
        const size_t codes_bytes = static_cast<size_t>(n) * kNEmbd;
        const size_t mix_bytes = codes_bytes * sizeof(uint16_t);
        const size_t q8p_bytes = strata::poly::prefill_q8::act_bytes(n, kNEmbd);
        const size_t scales_bytes = static_cast<size_t>(kNEmbd / 32) * static_cast<size_t>(sc_ld) * sizeof(float);

        OverlapGuard on(1);
        ck(cudaMemsetAsync(b.ref_mixed, 0, mix_bytes, st), "zero dual ref m");
        ck(cudaMemsetAsync(b.ref_q8p, 0, q8p_bytes, st), "zero dual ref q");
        const bool ok_ref = strata::poly::q4_gr_up_overlap_ada_try(
            b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.ref_mixed, reinterpret_cast<int8_t*>(b.ref_q8p),
            strata::poly::prefill_q8::act_scales(b.ref_q8p, n, kNEmbd), sc_ld, n, kNEmbd, k, 2, st);
        ck(cudaStreamSynchronize(st), "sync dual ref");
        expect(ok_ref, "dual-stream single-stream reference launches cleanly");

        cudaStream_t st1 = nullptr, st2 = nullptr;
        ck(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking), "create st1");
        ck(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking), "create st2");
        ck(cudaMemsetAsync(b.arm_mixed, 0, mix_bytes, st1), "zero st1 m");
        ck(cudaMemsetAsync(b.arm_q8p, 0, q8p_bytes, st1), "zero st1 q");
        ck(cudaMemsetAsync(b.sep_mixed, 0, mix_bytes, st2), "zero st2 m");
        ck(cudaMemsetAsync(b.sep_codes, 0, codes_bytes, st2), "zero st2 c");
        ck(cudaMemsetAsync(b.sep_scales, 0, scales_bytes, st2), "zero st2 s");

        bool ok_both = true;
        for (int it = 0; it < 4; ++it) {
            ok_both &= strata::poly::q4_gr_up_overlap_ada_try(
                b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.arm_mixed, reinterpret_cast<int8_t*>(b.arm_q8p),
                strata::poly::prefill_q8::act_scales(b.arm_q8p, n, kNEmbd), sc_ld, n, kNEmbd, k, 2, st1);
            ok_both &= strata::poly::q4_gr_up_overlap_ada_try(
                b.lob, b.wup, b.r_bf16, b.rs, b.w_norm, b.sep_mixed, reinterpret_cast<int8_t*>(b.sep_codes),
                reinterpret_cast<float*>(b.sep_scales), sc_ld, n, kNEmbd, k, 2, st2);
        }
        ck(cudaStreamSynchronize(st1), "sync st1");
        ck(cudaStreamSynchronize(st2), "sync st2");
        expect(ok_both, "concurrent dual-stream overlap launches succeed");

        std::vector<uint8_t> rm(mix_bytes), m1(mix_bytes), m2(mix_bytes);
        std::vector<uint8_t> rc(codes_bytes), c1(codes_bytes), c2(codes_bytes);
        std::vector<uint8_t> rs_b(scales_bytes), s1_b(scales_bytes), s2_b(scales_bytes);
        ck(cudaMemcpy(rm.data(), b.ref_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h dual rm");
        ck(cudaMemcpy(m1.data(), b.arm_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h dual m1");
        ck(cudaMemcpy(m2.data(), b.sep_mixed, mix_bytes, cudaMemcpyDeviceToHost), "d2h dual m2");
        ck(cudaMemcpy(rc.data(), b.ref_q8p, codes_bytes, cudaMemcpyDeviceToHost), "d2h dual rc");
        ck(cudaMemcpy(c1.data(), b.arm_q8p, codes_bytes, cudaMemcpyDeviceToHost), "d2h dual c1");
        ck(cudaMemcpy(c2.data(), b.sep_codes, codes_bytes, cudaMemcpyDeviceToHost), "d2h dual c2");
        ck(cudaMemcpy(rs_b.data(), strata::poly::prefill_q8::act_scales(b.ref_q8p, n, kNEmbd), scales_bytes,
                      cudaMemcpyDeviceToHost), "d2h dual rs");
        ck(cudaMemcpy(s1_b.data(), strata::poly::prefill_q8::act_scales(b.arm_q8p, n, kNEmbd), scales_bytes,
                      cudaMemcpyDeviceToHost), "d2h dual s1");
        ck(cudaMemcpy(s2_b.data(), b.sep_scales, scales_bytes, cudaMemcpyDeviceToHost), "d2h dual s2");

        expect(std::memcmp(rm.data(), m1.data(), mix_bytes) == 0 &&
                   std::memcmp(rm.data(), m2.data(), mix_bytes) == 0 &&
                   std::memcmp(rc.data(), c1.data(), codes_bytes) == 0 &&
                   std::memcmp(rc.data(), c2.data(), codes_bytes) == 0 &&
                   std::memcmp(rs_b.data(), s1_b.data(), scales_bytes) == 0 &&
                   std::memcmp(rs_b.data(), s2_b.data(), scales_bytes) == 0,
               "dual-stream concurrent launches match single-stream reference 0-ULP bit-exact");

        ck(cudaStreamDestroy(st1), "destroy st1");
        ck(cudaStreamDestroy(st2), "destroy st2");
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("poly_gr_up_overlap_ada_test: no CUDA device; skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    int max_optin = 0;
    ck(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "optin attr");
    std::printf("poly_gr_up_overlap_ada_test: GPU %s (sm_%d%d, maxOptinSMEM=%d B)\n",
                prop.name, prop.major, prop.minor, max_optin);
    if (prop.major < 8 || max_optin < 49184) {
        std::printf("poly_gr_up_overlap_ada_test: GPU lacks SM80+ / 49 KiB opt-in SMEM; skipping\n");
        return 77;
    }

    cudaStream_t st{};
    ck(cudaStreamCreate(&st), "stream");

    TestBufs b{};
    alloc_bufs(b);

    // Must run BEFORE any other launch so capture-before-preload path is exercised on virgin g_optin[0]==0!
    test_capture_before_and_after_preload(b, st);
    test_policy_and_fail_closed_guards(b, st);

    const int modes[] = {0, 1, 2};
    const int ks[] = {32, 64, 96, 160, 256};
    const int ns[] = {1, 17, 127, 128, 129, 255, 1024, 2999, 3072};
    for (int mode : modes) {
        for (int k : ks) {
            for (int n : ns) {
                run_parity_case(b, mode, k, n, st);
            }
        }
    }
    test_non_2048_and_custom_sc_ld(b, st);
    test_extreme_values_and_dual_stream(b, st);

    free_bufs(b);
    ck(cudaStreamDestroy(st), "destroy stream");

    std::printf("poly_gr_up_overlap_ada_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
