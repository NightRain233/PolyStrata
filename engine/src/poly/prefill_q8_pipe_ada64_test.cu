// src/poly/prefill_q8_pipe_ada64_test.cu - L1 correctness (0-ULP bit-exact), canary, CUDA Graph capture,
// policy, rollback, and optional Cold-L2 benchmark tests for prefill_q8_pipe_ada64.
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "prefill_q8_pipe_ada64.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace q8 = strata::poly::prefill_q8;
namespace topo_ns = strata::poly::cuda_detail;

int g_failures = 0;

#define CHECK(cond, msg)                                                                                          \
    do {                                                                                                          \
        if (!(cond)) {                                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                \
            ++g_failures;                                                                                         \
        }                                                                                                         \
    } while (0)

#define CK(call)                                                                                                  \
    do {                                                                                                          \
        const cudaError_t err__ = (call);                                                                         \
        if (err__ != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "CUDA error [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(1);                                                                                         \
        }                                                                                                         \
    } while (0)

constexpr uint8_t kCanaryByte = 0x5au;
constexpr size_t kCanaryBytes = 4096u;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

struct GuardedBuf {
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = bytes;
        CK(cudaMalloc(&raw, kCanaryBytes + payload_bytes + kCanaryBytes));
        reset_canaries();
    }
    void reset_canaries() {
        CK(cudaMemset(raw, kCanaryByte, kCanaryBytes));
        CK(cudaMemset(raw + kCanaryBytes + payload_bytes, kCanaryByte, kCanaryBytes));
    }
    void* ptr() const { return raw + kCanaryBytes; }
    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> pre(kCanaryBytes), post(kCanaryBytes);
        CK(cudaMemcpy(pre.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(post.data(), raw + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            if (pre[i] != kCanaryByte) {
                std::fprintf(stderr, "CANARY FAIL (%s): pre[%zu]=0x%02x\n", tag, i, pre[i]);
                return false;
            }
            if (post[i] != kCanaryByte) {
                std::fprintf(stderr, "CANARY FAIL (%s): post[%zu]=0x%02x\n", tag, i, post[i]);
                return false;
            }
        }
        return true;
    }
    void free_buf() {
        if (raw) {
            cudaFree(raw);
            raw = nullptr;
            payload_bytes = 0;
        }
    }
    ~GuardedBuf() { free_buf(); }
};

struct DeviceAct {
    void* d_act = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;

    void init(int64_t r, int64_t c, uint64_t seed) {
        free_buf();
        rows = r;
        cols = c;
        const size_t bytes = q8::act_bytes(rows, cols);
        CK(cudaMalloc(&d_act, bytes));
        std::vector<float> h_x(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        XorShift64 rng(seed);
        for (float& v : h_x) v = rng.uniform(-2.5f, 2.5f);
        float* d_x = nullptr;
        CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        q8::quantize_f32(d_x, rows, cols, cols, d_act, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_x));
    }
    void free_buf() {
        if (d_act) {
            cudaFree(d_act);
            d_act = nullptr;
        }
    }
    ~DeviceAct() { free_buf(); }
};

struct DeviceWt {
    int8_t* d_codes = nullptr;
    uint16_t* d_scales_t = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;

    void init(int64_t r, int64_t c, uint64_t seed) {
        free_buf();
        rows = r;
        cols = c;
        const int64_t kb = cols >> 5;
        const int64_t sc_ld = q8::scale_plane_ld(rows);
        std::vector<int8_t> h_codes(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        std::vector<uint16_t> h_sc(static_cast<size_t>(kb) * static_cast<size_t>(sc_ld), 0u);
        XorShift64 rng(seed);
        for (int8_t& q : h_codes) q = static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127);
        for (int64_t b = 0; b < kb; ++b) {
            for (int64_t row = 0; row < rows; ++row) {
                const float d = rng.uniform(1e-4f, 4e-2f);
                h_sc[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(row)] =
                    __half_as_ushort(__float2half_rn(d));
            }
        }
        CK(cudaMalloc(&d_codes, h_codes.size()));
        CK(cudaMalloc(&d_scales_t, h_sc.size() * sizeof(uint16_t)));
        CK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_scales_t, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    void free_buf() {
        if (d_codes) cudaFree(d_codes);
        if (d_scales_t) cudaFree(d_scales_t);
        d_codes = nullptr;
        d_scales_t = nullptr;
    }
    ~DeviceWt() { free_buf(); }
};

topo_ns::CudaHwTopo make_sm89_16g_wddm_fixture() {
    topo_ns::CudaHwTopo t{};
    t.sm_major = 8;
    t.sm_minor = 9;
    t.sm_count = 34;
    t.total_vram_bytes = uint64_t(16) << 30;
    t.host_ram_bytes = uint64_t(32) << 30;
    t.is_windows = true;
    t.is_wddm = true;
    t.cuda_runtime_ver = 12080;
    t.cuda_driver_ver = 12080;
    return t;
}

void test_pure_policy_matrix() {
    using V = q8::PipeAda64Variant;
    using H = q8::TileHint;

    // Lower-bound / invalid rows, tiles_64, w_cols
    CHECK(q8::pick_pipe_ada64_variant(0, 4, 2048, H::Auto) == V::None, "rows=0 -> None");
    CHECK(q8::pick_pipe_ada64_variant(255, 4, 2048, H::Auto) == V::None, "rows=255 -> None");
    CHECK(q8::pick_pipe_ada64_variant(255, 4, 8192, H::Auto) == V::None, "rows=255 K=8192 -> None");
    CHECK(q8::pick_pipe_ada64_variant(256, 0, 2048, H::Auto) == V::None, "tiles_64=0 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 0, H::Auto) == V::None, "w_cols=0 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 32, H::Auto) == V::None, "w_cols=32 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 96, H::Auto) == V::None, "w_cols=96 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 2080, H::Auto) == V::None, "w_cols=2080 -> None");

    // Pipe64x64Bk64 selection: rows >= 256 && w_cols <= 4096 && (w_cols & 63) == 0
    CHECK(q8::pick_pipe_ada64_variant(256, 1, 64, H::Auto) == V::Pipe64x64Bk64, "rows=256 K=64 -> Bk64");
    CHECK(q8::pick_pipe_ada64_variant(256, 1, 512, H::Auto) == V::Pipe64x64Bk64, "rows=256 K=512 -> Bk64");
    CHECK(q8::pick_pipe_ada64_variant(1024, 192, 2048, H::Auto) == V::Pipe64x64Bk64, "T1 1024x12288x2048 -> Bk64");
    CHECK(q8::pick_pipe_ada64_variant(1024, 32, 4096, H::Auto) == V::Pipe64x64Bk64, "T2 1024x2048x4096 -> Bk64");
    CHECK(q8::pick_pipe_ada64_variant(1024, 16, 2048, H::Tile64) == V::Pipe64x64Bk64, "Tile64 K=2048 -> Bk64");

    // Pipe64x64Bk128 selection: rows >= 256 && w_cols > 4096 && (w_cols & 127) == 0
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 4160, H::Auto) == V::None, "K=4160 (>4096, %128!=0) -> None");
    CHECK(q8::pick_pipe_ada64_variant(256, 1, 4224, H::Auto) == V::Pipe64x64Bk128, "rows=256 K=4224 -> Bk128");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 8192, H::Auto) == V::Pipe64x64Bk128, "T3a 1024x256x8192 -> Bk128");
    CHECK(q8::pick_pipe_ada64_variant(1024, 5, 8192, H::Auto) == V::Pipe64x64Bk128, "T3b 1024x260x8192 -> Bk128");
    CHECK(q8::pick_pipe_ada64_variant(1024, 5, 8192, H::Tile64) == V::Pipe64x64Bk128, "Tile64 K=8192 -> Bk128");

    // TileHint::Tile128 always yields None so legacy 128x128 tests stay untouched
    CHECK(q8::pick_pipe_ada64_variant(1024, 192, 2048, H::Tile128) == V::None, "Tile128 K=2048 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 32, 4096, H::Tile128) == V::None, "Tile128 K=4096 -> None");
    CHECK(q8::pick_pipe_ada64_variant(1024, 4, 8192, H::Tile128) == V::None, "Tile128 K=8192 -> None");
}

void test_tier_and_override_wiring() {
    topo_ns::reset_active_cuda_tier_defaults();
    q8::prefill_q8_pipe_ada64_override(-1);
    CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "virgin tier defaults -> disabled");

    const topo_ns::CudaHwTopo t89_16 = make_sm89_16g_wddm_fixture();
    topo_ns::CudaTierContext ctx{};
    ctx.all_cached = false;
    ctx.split = false;
    ctx.dump = false;
    ctx.is_muse_glimmer = false;

    const auto d_on = topo_ns::cuda_tier_defaults(t89_16, ctx, /*autotune_on=*/true);
    CHECK(d_on.cuda_q8_ldsm_pipe64, "sm89-16g-wddm-32g settled !dump !muse -> cuda_q8_ldsm_pipe64=true");
    topo_ns::set_cuda_autotune_override_for_test(1);
    topo_ns::set_active_cuda_tier_defaults(d_on);
    CHECK(q8::prefill_q8_pipe_ada64_enabled(), "active sm89-16g-wddm-32g + autotune=1 -> enabled");

    // Atomic rollback via STRATA_CUDA_AUTOTUNE=0 (even while tier snapshot stays set)
    topo_ns::set_cuda_autotune_override_for_test(0);
    CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "cuda_autotune_enabled()==false must force disabled");
    topo_ns::set_cuda_autotune_override_for_test(1);
    CHECK(q8::prefill_q8_pipe_ada64_enabled(), "restoring autotune=1 re-enables tier flag");

    // dump=true and is_muse_glimmer=true keep cuda_q8_ldsm_pipe64 strictly OFF
    {
        topo_ns::CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const auto d_dump = topo_ns::cuda_tier_defaults(t89_16, ctx_dump, /*autotune_on=*/true);
        CHECK(!d_dump.cuda_q8_ldsm_pipe64, "dump=true -> cuda_q8_ldsm_pipe64=false");
        topo_ns::set_active_cuda_tier_defaults(d_dump);
        CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "dump=true snapshot -> disabled");

        topo_ns::CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const auto d_muse = topo_ns::cuda_tier_defaults(t89_16, ctx_muse, /*autotune_on=*/true);
        CHECK(!d_muse.cuda_q8_ldsm_pipe64, "is_muse_glimmer=true -> cuda_q8_ldsm_pipe64=false");
        topo_ns::set_active_cuda_tier_defaults(d_muse);
        CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "is_muse_glimmer=true snapshot -> disabled");
    }

    const auto d_off = topo_ns::cuda_tier_defaults(t89_16, ctx, /*autotune_on=*/false);
    topo_ns::set_active_cuda_tier_defaults(d_off);
    CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "autotune=0 tier defaults -> disabled");

    // Explicit test override precedence
    q8::prefill_q8_pipe_ada64_override(1);
    CHECK(q8::prefill_q8_pipe_ada64_enabled(), "override(1) forces enabled");
    topo_ns::set_active_cuda_tier_defaults(d_on);
    q8::prefill_q8_pipe_ada64_override(0);
    CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "override(0) forces disabled");
    q8::prefill_q8_pipe_ada64_override(-1);
    CHECK(q8::prefill_q8_pipe_ada64_enabled(), "override(-1) restores tier default");
    topo_ns::reset_active_cuda_tier_defaults();
    topo_ns::set_cuda_autotune_override_for_test(-1);
    CHECK(!q8::prefill_q8_pipe_ada64_enabled(), "reset_active_cuda_tier_defaults restores disabled");
}

struct ParityDiffs {
    size_t bit_diffs = 0;
    size_t pad_diffs = 0;
    double max_abs = 0.0;
};

ParityDiffs compare_f32_outputs(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got,
                                const std::vector<uint32_t>& init, int64_t ntok, int64_t rows, int64_t ld) {
    ParityDiffs d{};
    for (int64_t tk = 0; tk < ntok; ++tk) {
        const size_t base = static_cast<size_t>(tk) * static_cast<size_t>(ld);
        for (int64_t c = 0; c < ld; ++c) {
            const size_t idx = base + static_cast<size_t>(c);
            if (c < rows) {
                if (got[idx] != ref[idx]) {
                    ++d.bit_diffs;
                    float fr = 0.0f, fg = 0.0f;
                    std::memcpy(&fr, &ref[idx], sizeof(float));
                    std::memcpy(&fg, &got[idx], sizeof(float));
                    const double ad = std::fabs(static_cast<double>(fr) - static_cast<double>(fg));
                    if (ad > d.max_abs) d.max_abs = ad;
                }
            } else {
                if (got[idx] != init[idx] || ref[idx] != init[idx]) ++d.pad_diffs;
            }
        }
    }
    return d;
}

ParityDiffs compare_bf16_outputs(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got,
                                 const std::vector<uint16_t>& init, int64_t ntok, int64_t rows, int64_t ld) {
    ParityDiffs d{};
    for (int64_t tk = 0; tk < ntok; ++tk) {
        const size_t base = static_cast<size_t>(tk) * static_cast<size_t>(ld);
        for (int64_t c = 0; c < ld; ++c) {
            const size_t idx = base + static_cast<size_t>(c);
            if (c < rows) {
                if (got[idx] != ref[idx]) ++d.bit_diffs;
            } else {
                if (got[idx] != init[idx] || ref[idx] != init[idx]) ++d.pad_diffs;
            }
        }
    }
    return d;
}

size_t count_bit_diffs_u32(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t diffs = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

// Run BEFORE any preload() or eager prefill_q8_pipe_ada64_try() to test:
//  1. Cold un-preloaded capture of BOTH Pipe64x64Bk64 and Pipe64x64Bk128 fails closed (0 sticky error).
//  2. preload() during blocking Global capture + concurrent call on st_other during Global capture does NOT
//     poison g_ptx80_ready (subsequent eager launches of BOTH variants succeed with 0-ULP parity!).
//  3. Post-preload warm capture + replay of BOTH variants succeeds under ThreadLocal, Global, and Relaxed modes.
void test_cuda_graph_capture_safety() {
    cudaStream_t st = nullptr;
    cudaStream_t st_other = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st_other, cudaStreamNonBlocking));

    DeviceAct act64, act128;
    DeviceWt wt64, wt128;
    act64.init(256, 256, 0x1111ull);
    wt64.init(256, 256, 0x3333ull);
    act128.init(256, 4224, 0x2222ull);
    wt128.init(128, 4224, 0x4444ull);

    GuardedBuf dst_ref64, dst_ref128, dst_got;
    dst_ref64.alloc(size_t(256) * 256 * sizeof(float));
    dst_ref128.alloc(size_t(256) * 128 * sizeof(float));
    dst_got.alloc(size_t(256) * 256 * sizeof(float));

    // Reference outputs from legacy gemm_cpasync_kernel (override=0).
    q8::set_tile_hint(q8::TileHint::Auto);
    q8::prefill_q8_pipe_ada64_override(0);
    q8::Segment s64_ref{wt64.d_codes, 256, wt64.d_scales_t, static_cast<float*>(dst_ref64.ptr()), 256, 1.0f};
    CHECK(q8::gemm_segmented(&s64_ref, 1, 256, act64.d_act, 256, q8::Epilogue::Store, st),
          "capture ref bk64 legacy launch");
    q8::Segment s128_ref{wt128.d_codes, 128, wt128.d_scales_t, static_cast<float*>(dst_ref128.ptr()), 128, 1.0f};
    CHECK(q8::gemm_segmented(&s128_ref, 1, 4224, act128.d_act, 256, q8::Epilogue::Store, st),
          "capture ref bk128 legacy launch");
    CK(cudaStreamSynchronize(st));
    std::vector<uint32_t> h_ref64(size_t(256) * 256);
    std::vector<uint32_t> h_ref128(size_t(256) * 128);
    CK(cudaMemcpy(h_ref64.data(), dst_ref64.ptr(), h_ref64.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref128.data(), dst_ref128.ptr(), h_ref128.size() * 4, cudaMemcpyDeviceToHost));

    q8::prefill_q8_pipe_ada64_override(1);
    q8::Segment s64_got = s64_ref;
    s64_got.dst = static_cast<float*>(dst_got.ptr());
    q8::Segment s128_got = s128_ref;
    s128_got.dst = static_cast<float*>(dst_got.ptr());

    // 1. Cold un-preloaded capture of Pipe64x64Bk64 MUST fail closed (PTX/binary >= 80 unverified).
    {
        cudaGraph_t g_cold = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool cold64_ok =
            q8::prefill_q8_pipe_ada64_try(&s64_got, 1, 256, act64.d_act, 256, q8::Epilogue::Store, st);
        CK(cudaStreamEndCapture(st, &g_cold));
        CHECK(!cold64_ok, "cold un-preloaded capture of Pipe64x64Bk64 must fail-closed");
        CHECK(cudaGetLastError() == cudaSuccess, "cold capture bk64 must leave zero sticky CUDA errors");
        CK(cudaGraphDestroy(g_cold));
    }

    // 2. Cold un-preloaded capture of Pipe64x64Bk128 MUST fail closed (0 sticky error).
    {
        cudaGraph_t g_cold = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool cold128_ok =
            q8::prefill_q8_pipe_ada64_try(&s128_got, 1, 4224, act128.d_act, 256, q8::Epilogue::Store, st);
        CK(cudaStreamEndCapture(st, &g_cold));
        CHECK(!cold128_ok, "cold un-preloaded capture of Pipe64x64Bk128 must fail-closed");
        CHECK(cudaGetLastError() == cudaSuccess, "cold capture bk128 must leave zero sticky CUDA errors");
        CK(cudaGraphDestroy(g_cold));
    }

    // 3a. preload() during Global capture on a blocking stream must clear error and NOT poison cache.
    {
        cudaStream_t st_blk = nullptr;
        CK(cudaStreamCreate(&st_blk));
        cudaGraph_t g_blk = nullptr;
        CK(cudaStreamBeginCapture(st_blk, cudaStreamCaptureModeGlobal));
        q8::prefill_q8_pipe_ada64_preload(-1);
        const cudaError_t e_end = cudaStreamEndCapture(st_blk, &g_blk);
        if (e_end != cudaSuccess) {
            (void) cudaGetLastError();
        } else if (g_blk) {
            CK(cudaGraphDestroy(g_blk));
        }
        CHECK(cudaGetLastError() == cudaSuccess, "preload during blocking Global capture leaves zero sticky errors");
        CK(cudaStreamDestroy(st_blk));
    }

    // 3b. Call on st_other while st is in Global capture BEFORE eager init:
    //     must leave zero sticky errors and NOT poison g_ptx80_ready with -1.
    {
        GuardedBuf dst_other;
        dst_other.alloc(size_t(256) * 128 * sizeof(float));
        q8::Segment s128_other = s128_ref;
        s128_other.dst = static_cast<float*>(dst_other.ptr());

        cudaGraph_t g_glob = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool other_ok =
            q8::prefill_q8_pipe_ada64_try(&s128_other, 1, 4224, act128.d_act, 256, q8::Epilogue::Store, st_other);
        const cudaError_t e_end = cudaStreamEndCapture(st, &g_glob);
        if (e_end != cudaSuccess) {
            (void) cudaGetLastError();
        } else if (g_glob) {
            CK(cudaGraphDestroy(g_glob));
        }
        if (other_ok) {
            CK(cudaStreamSynchronize(st_other));
            std::vector<uint32_t> h_other(h_ref128.size());
            CK(cudaMemcpy(h_other.data(), dst_other.ptr(), h_other.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(count_bit_diffs_u32(h_ref128, h_other) == 0,
                  "concurrent other-stream Pipe64x64Bk128 during Global capture 0-ULP");
            CHECK(dst_other.check_canaries("other_stream_global"), "concurrent other-stream canaries");
        }
        CHECK(cudaGetLastError() == cudaSuccess, "Global capture cleanup leaves zero sticky CUDA errors");

        // Subsequent eager launches (without calling preload()) MUST succeed, proving zero -1 cache poisoning!
        CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref64.size() * 4, st));
        CHECK(q8::prefill_q8_pipe_ada64_try(&s64_got, 1, 256, act64.d_act, 256, q8::Epilogue::Store, st),
              "eager Pipe64x64Bk64 after Global capture must succeed (not poisoned)");
        CK(cudaStreamSynchronize(st));
        std::vector<uint32_t> h_got64(h_ref64.size());
        CK(cudaMemcpy(h_got64.data(), dst_got.ptr(), h_got64.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h_ref64, h_got64) == 0, "post-Global eager Pipe64x64Bk64 0-ULP");

        CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref128.size() * 4, st));
        CHECK(q8::prefill_q8_pipe_ada64_try(&s128_got, 1, 4224, act128.d_act, 256, q8::Epilogue::Store, st),
              "eager Pipe64x64Bk128 after Global capture must succeed (not poisoned)");
        CK(cudaStreamSynchronize(st));
        std::vector<uint32_t> h_got128(h_ref128.size());
        CK(cudaMemcpy(h_got128.data(), dst_got.ptr(), h_got128.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h_ref128, h_got128) == 0, "post-Global eager Pipe64x64Bk128 0-ULP");
    }

    // 4. Preload + warm capture & replay of BOTH variants under ThreadLocal, Global, and Relaxed modes!
    q8::prefill_q8_pipe_ada64_preload(-1);
    CHECK(cudaGetLastError() == cudaSuccess, "prefill_q8_pipe_ada64_preload must succeed cleanly");

    const cudaStreamCaptureMode kModes[3] = {
        cudaStreamCaptureModeThreadLocal,
        cudaStreamCaptureModeGlobal,
        cudaStreamCaptureModeRelaxed,
    };
    const char* const kModeNames[3] = {"ThreadLocal", "Global", "Relaxed"};
    for (int m = 0; m < 3; ++m) {
        // Pipe64x64Bk64
        {
            CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref64.size() * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            CK(cudaStreamBeginCapture(st, kModes[m]));
            const bool ok =
                q8::prefill_q8_pipe_ada64_try(&s64_got, 1, 256, act64.d_act, 256, q8::Epilogue::Store, st);
            CK(cudaStreamEndCapture(st, &g));
            CHECK(ok, kModeNames[m]);
            CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            std::vector<uint32_t> h_got(h_ref64.size());
            CK(cudaMemcpy(h_got.data(), dst_got.ptr(), h_got.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(count_bit_diffs_u32(h_ref64, h_got) == 0, "warm-captured Pipe64x64Bk64 0-ULP");
            CHECK(dst_got.check_canaries(kModeNames[m]), "warm-captured Pipe64x64Bk64 canaries");
            CK(cudaGraphExecDestroy(e));
            CK(cudaGraphDestroy(g));
        }
        // Pipe64x64Bk128
        {
            CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref128.size() * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            CK(cudaStreamBeginCapture(st, kModes[m]));
            const bool ok =
                q8::prefill_q8_pipe_ada64_try(&s128_got, 1, 4224, act128.d_act, 256, q8::Epilogue::Store, st);
            CK(cudaStreamEndCapture(st, &g));
            CHECK(ok, kModeNames[m]);
            CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            std::vector<uint32_t> h_got(h_ref128.size());
            CK(cudaMemcpy(h_got.data(), dst_got.ptr(), h_got.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(count_bit_diffs_u32(h_ref128, h_got) == 0, "warm-captured Pipe64x64Bk128 0-ULP");
            CHECK(dst_got.check_canaries(kModeNames[m]), "warm-captured Pipe64x64Bk128 canaries");
            CK(cudaGraphExecDestroy(e));
            CK(cudaGraphDestroy(g));
        }
    }

    CK(cudaStreamDestroy(st_other));
    CK(cudaStreamDestroy(st));
}

struct SegCase {
    int64_t rows;
    int64_t ld;
    float out_scale;
    bool has_gate;
    int epi_override;
};

void run_parity_case(const char* name, int64_t ntok, int64_t w_cols, q8::Epilogue base_epi,
                     const std::vector<SegCase>& specs, q8::TileHint hint, bool expect_pipe_hit, uint64_t seed) {
    DeviceAct act;
    act.init(ntok, w_cols, seed);

    const int nseg = static_cast<int>(specs.size());
    std::vector<DeviceWt> wts(nseg);
    std::vector<GuardedBuf> ref_bufs(nseg), got_bufs(nseg);
    std::vector<float*> d_gates(nseg, nullptr);
    std::vector<std::vector<uint8_t>> init_bytes(nseg);

    XorShift64 rng(seed ^ 0xabcdef1234567890ull);
    for (int i = 0; i < nseg; ++i) {
        wts[i].init(specs[i].rows, w_cols, seed + static_cast<uint64_t>(i + 1) * 131u);
        const int eff_epi = (specs[i].epi_override >= 0) ? specs[i].epi_override : static_cast<int>(base_epi);
        const size_t elem_b = (eff_epi == static_cast<int>(q8::Epilogue::StoreBF16)) ? sizeof(uint16_t) : sizeof(float);
        const size_t bytes = static_cast<size_t>(ntok) * static_cast<size_t>(specs[i].ld) * elem_b;
        ref_bufs[i].alloc(bytes);
        got_bufs[i].alloc(bytes);
        init_bytes[i].resize(bytes);
        if (eff_epi == static_cast<int>(q8::Epilogue::Add)) {
            auto* f = reinterpret_cast<float*>(init_bytes[i].data());
            const size_t nf = bytes / sizeof(float);
            for (size_t k = 0; k < nf; ++k) f[k] = rng.uniform(-1.0f, 1.0f);
        } else {
            std::memset(init_bytes[i].data(), 0xa5, bytes);
        }
        CK(cudaMemcpy(ref_bufs[i].ptr(), init_bytes[i].data(), bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(got_bufs[i].ptr(), init_bytes[i].data(), bytes, cudaMemcpyHostToDevice));
        if (specs[i].has_gate) {
            std::vector<float> hg(static_cast<size_t>(ntok));
            for (float& g : hg) g = rng.uniform(-4.0f, 4.0f);
            CK(cudaMalloc(&d_gates[i], hg.size() * sizeof(float)));
            CK(cudaMemcpy(d_gates[i], hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    q8::Segment seg_ref[q8::kMaxSegments]{};
    q8::Segment seg_got[q8::kMaxSegments]{};
    for (int i = 0; i < nseg; ++i) {
        seg_ref[i] = {wts[i].d_codes, specs[i].rows, wts[i].d_scales_t, static_cast<float*>(ref_bufs[i].ptr()),
                      specs[i].ld, specs[i].out_scale, d_gates[i], specs[i].epi_override};
        seg_got[i] = {wts[i].d_codes, specs[i].rows, wts[i].d_scales_t, static_cast<float*>(got_bufs[i].ptr()),
                      specs[i].ld, specs[i].out_scale, d_gates[i], specs[i].epi_override};
    }

    q8::set_tile_hint(hint);
    q8::prefill_q8_pipe_ada64_override(0);
    CHECK(q8::gemm_segmented(seg_ref, nseg, w_cols, act.d_act, ntok, base_epi, nullptr), name);
    CK(cudaDeviceSynchronize());

    q8::prefill_q8_pipe_ada64_override(1);
    const bool hit = q8::prefill_q8_pipe_ada64_try(seg_got, nseg, w_cols, act.d_act, ntok, base_epi, nullptr);
    CHECK(hit == expect_pipe_hit, name);
    if (!hit) {
        CHECK(q8::gemm_segmented(seg_got, nseg, w_cols, act.d_act, ntok, base_epi, nullptr), name);
    }
    CK(cudaDeviceSynchronize());

    for (int i = 0; i < nseg; ++i) {
        CHECK(got_bufs[i].check_canaries(name), name);
        const int eff_epi = (specs[i].epi_override >= 0) ? specs[i].epi_override : static_cast<int>(base_epi);
        const size_t bytes = init_bytes[i].size();
        if (eff_epi == static_cast<int>(q8::Epilogue::StoreBF16)) {
            std::vector<uint16_t> h0(bytes / 2), h1(bytes / 2), hi(bytes / 2);
            std::memcpy(hi.data(), init_bytes[i].data(), bytes);
            CK(cudaMemcpy(h0.data(), ref_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), got_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            const ParityDiffs d = compare_bf16_outputs(h0, h1, hi, ntok, specs[i].rows, specs[i].ld);
            if (d.bit_diffs != 0 || d.pad_diffs != 0) {
                std::fprintf(stderr, "0-ULP BF16 FAIL (%s seg %d): bit_diffs=%zu pad_diffs=%zu\n",
                             name, i, d.bit_diffs, d.pad_diffs);
                ++g_failures;
            }
        } else {
            std::vector<uint32_t> h0(bytes / 4), h1(bytes / 4), hi(bytes / 4);
            std::memcpy(hi.data(), init_bytes[i].data(), bytes);
            CK(cudaMemcpy(h0.data(), ref_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), got_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            const ParityDiffs d = compare_f32_outputs(h0, h1, hi, ntok, specs[i].rows, specs[i].ld);
            if (d.bit_diffs != 0 || d.pad_diffs != 0 || d.max_abs != 0.0) {
                std::fprintf(stderr, "0-ULP FP32 FAIL (%s seg %d): bit_diffs=%zu pad_diffs=%zu max_abs=%.3e\n",
                             name, i, d.bit_diffs, d.pad_diffs, d.max_abs);
                ++g_failures;
            }
        }
        if (d_gates[i]) cudaFree(d_gates[i]);
    }
    q8::set_tile_hint(q8::TileHint::Auto);
}

void test_0ulp_parity_and_fail_closed() {
    // 1. All 5 real 4060 Ti production shapes + sh_down (0-ULP exact vs legacy gemm_segmented)
    run_parity_case("T1_gdn_in_proj_1024x12288x2048", 1024, 2048, q8::Epilogue::Store,
                    {{12288, 12288, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x101ull);
    run_parity_case("T2_o_proj_1024x2048x4096", 1024, 4096, q8::Epilogue::Store,
                    {{2048, 2048, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x102ull);
    run_parity_case("T3a_gr_down_1024x256x8192", 1024, 8192, q8::Epilogue::Store,
                    {{256, 256, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x103ull);
    run_parity_case("T3b_gr_down_1024x260x8192", 1024, 8192, q8::Epilogue::Store,
                    {{260, 260, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x104ull);
    run_parity_case("T4_sh_gu_1024x1024x2048", 1024, 2048, q8::Epilogue::Store,
                    {{1024, 1024, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x105ull);
    run_parity_case("T5_qsa_qkv_1024x4096x2048", 1024, 2048, q8::Epilogue::Store,
                    {{4096, 4096, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x106ull);
    run_parity_case("sh_down_1024x2048x512", 1024, 512, q8::Epilogue::Add,
                    {{2048, 2048, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x107ull);

    // 2. Pipe64x64Bk64 edge matrix: M=256 boundary, odd M=257/1023, odd N=131/259/1, padded ld_dst,
    //    single K-tile (K=64), K%128==64 (K=192), all 3 epilogues, out_scale, row_gate, nseg=2,3
    run_parity_case("bk64_m256_k64_single_ktile", 256, 64, q8::Epilogue::Store,
                    {{131, 141, 0.375f, true, -1}}, q8::TileHint::Auto, true, 0x201ull);
    run_parity_case("bk64_m257_odd_n259_add", 257, 192, q8::Epilogue::Add,
                    {{259, 271, 0.625f, true, -1}}, q8::TileHint::Auto, true, 0x202ull);
    run_parity_case("bk64_m1023_odd_n259_bf16", 1023, 512, q8::Epilogue::StoreBF16,
                    {{259, 263, 0.875f, true, -1}}, q8::TileHint::Auto, true, 0x203ull);
    run_parity_case("bk64_single_row_n1", 256, 128, q8::Epilogue::Store,
                    {{1, 5, 0.5f, true, -1}}, q8::TileHint::Auto, true, 0x204ull);
    run_parity_case("bk64_2seg_mixed_epi", 257, 320, q8::Epilogue::Store,
                    {
                        {131, 139, 0.75f, true, static_cast<int>(q8::Epilogue::Add)},
                        {259, 267, 1.25f, false, static_cast<int>(q8::Epilogue::StoreBF16)},
                    },
                    q8::TileHint::Auto, true, 0x205ull);
    run_parity_case("bk64_3seg_mixed_epi", 1023, 256, q8::Epilogue::Store,
                    {
                        {259, 269, 0.5f, true, static_cast<int>(q8::Epilogue::Store)},
                        {131, 137, 1.0f, false, static_cast<int>(q8::Epilogue::Add)},
                        {65, 73, 0.25f, true, static_cast<int>(q8::Epilogue::StoreBF16)},
                    },
                    q8::TileHint::Auto, true, 0x206ull);
    run_parity_case("bk64_tile64_hint_hit", 256, 512, q8::Epilogue::Store,
                    {{256, 264, 1.0f, false, -1}}, q8::TileHint::Tile64, true, 0x207ull);

    // 3. Pipe64x64Bk128 edge matrix: M=256/257/1023, odd N=131/259/1, padded ld_dst, odd k_tiles (K=4224=33*128),
    //    all 3 epilogues, out_scale, row_gate, nseg=2,3, Tile64 hint
    run_parity_case("bk128_m256_k4224_odd_ktiles_store", 256, 4224, q8::Epilogue::Store,
                    {{131, 143, 0.375f, true, -1}}, q8::TileHint::Auto, true, 0x301ull);
    run_parity_case("bk128_m257_k4224_add", 257, 4224, q8::Epilogue::Add,
                    {{259, 273, 1.125f, true, -1}}, q8::TileHint::Auto, true, 0x302ull);
    run_parity_case("bk128_m1023_k8192_bf16", 1023, 8192, q8::Epilogue::StoreBF16,
                    {{259, 265, 0.875f, true, -1}}, q8::TileHint::Auto, true, 0x303ull);
    run_parity_case("bk128_single_row_n1", 256, 4224, q8::Epilogue::Store,
                    {{1, 7, 0.5f, true, -1}}, q8::TileHint::Auto, true, 0x304ull);
    run_parity_case("bk128_3seg_mixed_epi", 257, 4224, q8::Epilogue::Store,
                    {
                        {131, 139, 0.5f, true, static_cast<int>(q8::Epilogue::Store)},
                        {67, 75, 1.0f, false, static_cast<int>(q8::Epilogue::Add)},
                        {259, 263, 0.25f, true, static_cast<int>(q8::Epilogue::StoreBF16)},
                    },
                    q8::TileHint::Tile64, true, 0x305ull);

    // 4. Intentional fallbacks (expect_pipe_hit=false): TileHint::Tile128, rows=255, K=4160 (>4096 & %128!=0)
    run_parity_case("tile128_hint_fallback", 1024, 2048, q8::Epilogue::Store,
                    {{256, 256, 1.0f, false, -1}}, q8::TileHint::Tile128, false, 0x401ull);
    run_parity_case("rows255_fallback", 255, 256, q8::Epilogue::Store,
                    {{128, 128, 1.0f, false, -1}}, q8::TileHint::Auto, false, 0x402ull);
    run_parity_case("k4160_fallback", 256, 4160, q8::Epilogue::Store,
                    {{128, 128, 1.0f, false, -1}}, q8::TileHint::Auto, false, 0x403ull);

    // 5. Fail-closed checks: unaligned pointers, K%64!=0, K=4160, rows<256, nseg=0/4, INT_MAX overflow, preload()
    {
        DeviceAct act;
        DeviceWt wt;
        act.init(256, 256, 0x501ull);
        wt.init(256, 256, 0x502ull);
        GuardedBuf dst;
        dst.alloc(size_t(256) * 256 * sizeof(float));
        q8::prefill_q8_pipe_ada64_override(1);
        q8::Segment s{wt.d_codes, 256, wt.d_scales_t, static_cast<float*>(dst.ptr()), 256, 1.0f};
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 0, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "nseg=0 fail-closed");
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 4, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "nseg=4 fail-closed");
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 96, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "K=96 fail-closed");
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 4160, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "K=4160 fail-closed");
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 256, act.d_act, 255, q8::Epilogue::Store, nullptr),
              "rows=255 fail-closed");
        const void* unaligned_act = static_cast<const uint8_t*>(act.d_act) + 4;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 256, unaligned_act, 256, q8::Epilogue::Store, nullptr),
              "unaligned act fail-closed");
        q8::Segment s_bad_w = s;
        s_bad_w.w = wt.d_codes + 4;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_bad_w, 1, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "unaligned w fail-closed");
        q8::Segment s_bad_sc = s;
        s_bad_sc.w_scales_t = wt.d_scales_t + 2;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_bad_sc, 1, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "unaligned w_scales_t fail-closed");
        q8::Segment s_bad_ld = s;
        s_bad_ld.ld_dst = 255;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_bad_ld, 1, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "ld_dst < s.rows fail-closed");
        // Signed 32-bit overflow boundaries
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 256, act.d_act, static_cast<int64_t>(INT_MAX),
                                             q8::Epilogue::Store, nullptr),
              "rows=INT_MAX overflow fail-closed");
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s, 1, 256, act.d_act, static_cast<int64_t>(INT_MAX) - 126,
                                             q8::Epilogue::Store, nullptr),
              "rows=INT_MAX-126 overflow fail-closed");
        q8::Segment s_ovf_rows = s;
        s_ovf_rows.rows = static_cast<int64_t>(INT_MAX);
        s_ovf_rows.ld_dst = s_ovf_rows.rows;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_ovf_rows, 1, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "s.rows=INT_MAX overflow fail-closed");
        s_ovf_rows.rows = static_cast<int64_t>(INT_MAX) - 126;
        s_ovf_rows.ld_dst = s_ovf_rows.rows;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_ovf_rows, 1, 256, act.d_act, 256, q8::Epilogue::Store, nullptr),
              "s.rows=INT_MAX-126 overflow fail-closed");
        q8::Segment s_ovf_grid = s;
        s_ovf_grid.rows = 1000000000LL;
        s_ovf_grid.ld_dst = s_ovf_grid.rows;
        CHECK(!q8::prefill_q8_pipe_ada64_try(&s_ovf_grid, 1, 256, act.d_act, 1000000000LL,
                                             q8::Epilogue::Store, nullptr),
              "tok_tiles*total_tiles>INT_MAX overflow fail-closed");
        q8::prefill_q8_pipe_ada64_preload(-1);
        q8::prefill_q8_pipe_ada64_preload(63);  // invalid/unplugged dev must not leak sticky error
        CHECK(cudaGetLastError() == cudaSuccess, "fail-closed & preload checks leave zero sticky CUDA errors");
    }

    // 6. Tier-driven E2E dispatch via gemm_segmented() with override(-1) + sm89-16g-wddm-32g active defaults
    {
        const topo_ns::CudaHwTopo t89_16 = make_sm89_16g_wddm_fixture();
        topo_ns::CudaTierContext ctx{};
        ctx.all_cached = false;
        const auto d_sm89_16 = topo_ns::cuda_tier_defaults(t89_16, ctx, /*autotune_on=*/true);

        DeviceAct act64, act128;
        DeviceWt wt64, wt128;
        act64.init(1024, 2048, 0x601ull);
        wt64.init(1024, 2048, 0x602ull);
        act128.init(1024, 8192, 0x603ull);
        wt128.init(260, 8192, 0x604ull);

        GuardedBuf ref64, tier64, ref128, tier128;
        ref64.alloc(size_t(1024) * 1024 * sizeof(float));
        tier64.alloc(size_t(1024) * 1024 * sizeof(float));
        ref128.alloc(size_t(1024) * 260 * sizeof(float));
        tier128.alloc(size_t(1024) * 260 * sizeof(float));

        q8::Segment sr64{wt64.d_codes, 1024, wt64.d_scales_t, static_cast<float*>(ref64.ptr()), 1024, 1.0f};
        q8::Segment st64{wt64.d_codes, 1024, wt64.d_scales_t, static_cast<float*>(tier64.ptr()), 1024, 1.0f};
        q8::Segment sr128{wt128.d_codes, 260, wt128.d_scales_t, static_cast<float*>(ref128.ptr()), 260, 1.0f};
        q8::Segment st128{wt128.d_codes, 260, wt128.d_scales_t, static_cast<float*>(tier128.ptr()), 260, 1.0f};

        q8::prefill_q8_pipe_ada64_override(0);
        CHECK(q8::gemm_segmented(&sr64, 1, 2048, act64.d_act, 1024, q8::Epilogue::Store, nullptr), "tier E2E ref64");
        CHECK(q8::gemm_segmented(&sr128, 1, 8192, act128.d_act, 1024, q8::Epilogue::Store, nullptr), "tier E2E ref128");
        CK(cudaDeviceSynchronize());

        q8::prefill_q8_pipe_ada64_override(-1);
        topo_ns::set_cuda_autotune_override_for_test(1);
        topo_ns::set_active_cuda_tier_defaults(d_sm89_16);
        CHECK(q8::prefill_q8_pipe_ada64_enabled(), "tier-driven override(-1) must enable pipe_ada64 on sm89-16g-wddm");
        CHECK(q8::gemm_segmented(&st64, 1, 2048, act64.d_act, 1024, q8::Epilogue::Store, nullptr),
              "tier-driven E2E gemm_segmented bk64");
        CHECK(q8::gemm_segmented(&st128, 1, 8192, act128.d_act, 1024, q8::Epilogue::Store, nullptr),
              "tier-driven E2E gemm_segmented bk128");
        CK(cudaDeviceSynchronize());

        std::vector<uint32_t> h0(size_t(1024) * 1024), h1(size_t(1024) * 1024);
        CK(cudaMemcpy(h0.data(), ref64.ptr(), h0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), tier64.ptr(), h1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h0, h1) == 0, "tier-driven E2E gemm_segmented bk64 0-ULP");
        CHECK(tier64.check_canaries("tier_e2e_bk64"), "tier-driven E2E bk64 canaries");

        std::vector<uint32_t> g0(size_t(1024) * 260), g1(size_t(1024) * 260);
        CK(cudaMemcpy(g0.data(), ref128.ptr(), g0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g1.data(), tier128.ptr(), g1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(g0, g1) == 0, "tier-driven E2E gemm_segmented bk128 0-ULP");
        CHECK(tier128.check_canaries("tier_e2e_bk128"), "tier-driven E2E bk128 canaries");

        topo_ns::reset_active_cuda_tier_defaults();
        topo_ns::set_cuda_autotune_override_for_test(-1);
    }

    // 7. Dual-stream concurrent launch: Pipe64x64Bk64 on st1 + Pipe64x64Bk128 on st2 concurrently
    {
        cudaStream_t st1 = nullptr, st2 = nullptr;
        CK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));

        DeviceAct act_a, act_b;
        DeviceWt wt_a, wt_b;
        act_a.init(1023, 2048, 0x701ull);
        wt_a.init(259, 2048, 0x702ull);
        act_b.init(257, 4224, 0x703ull);
        wt_b.init(131, 4224, 0x704ull);

        GuardedBuf ref_a, got_a, ref_b, got_b;
        ref_a.alloc(size_t(1023) * 259 * sizeof(float));
        got_a.alloc(size_t(1023) * 259 * sizeof(float));
        ref_b.alloc(size_t(257) * 131 * sizeof(float));
        got_b.alloc(size_t(257) * 131 * sizeof(float));

        q8::Segment s_ra{wt_a.d_codes, 259, wt_a.d_scales_t, static_cast<float*>(ref_a.ptr()), 259, 1.0f};
        q8::Segment s_ga{wt_a.d_codes, 259, wt_a.d_scales_t, static_cast<float*>(got_a.ptr()), 259, 1.0f};
        q8::Segment s_rb{wt_b.d_codes, 131, wt_b.d_scales_t, static_cast<float*>(ref_b.ptr()), 131, 1.0f};
        q8::Segment s_gb{wt_b.d_codes, 131, wt_b.d_scales_t, static_cast<float*>(got_b.ptr()), 131, 1.0f};

        q8::prefill_q8_pipe_ada64_override(0);
        CHECK(q8::gemm_segmented(&s_ra, 1, 2048, act_a.d_act, 1023, q8::Epilogue::Store, st1), "dual ref a");
        CHECK(q8::gemm_segmented(&s_rb, 1, 4224, act_b.d_act, 257, q8::Epilogue::Store, st2), "dual ref b");
        CK(cudaStreamSynchronize(st1));
        CK(cudaStreamSynchronize(st2));

        q8::prefill_q8_pipe_ada64_override(1);
        CHECK(q8::prefill_q8_pipe_ada64_try(&s_ga, 1, 2048, act_a.d_act, 1023, q8::Epilogue::Store, st1),
              "dual concurrent bk64 launch");
        CHECK(q8::prefill_q8_pipe_ada64_try(&s_gb, 1, 4224, act_b.d_act, 257, q8::Epilogue::Store, st2),
              "dual concurrent bk128 launch");
        CK(cudaStreamSynchronize(st1));
        CK(cudaStreamSynchronize(st2));

        std::vector<uint32_t> hra(size_t(1023) * 259), hga(size_t(1023) * 259);
        std::vector<uint32_t> hrb(size_t(257) * 131), hgb(size_t(257) * 131);
        CK(cudaMemcpy(hra.data(), ref_a.ptr(), hra.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hga.data(), got_a.ptr(), hga.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hrb.data(), ref_b.ptr(), hrb.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hgb.data(), got_b.ptr(), hgb.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(hra, hga) == 0, "dual-stream concurrent Pipe64x64Bk64 0-ULP");
        CHECK(count_bit_diffs_u32(hrb, hgb) == 0, "dual-stream concurrent Pipe64x64Bk128 0-ULP");
        CHECK(got_a.check_canaries("dual_a"), "dual-stream a canaries");
        CHECK(got_b.check_canaries("dual_b"), "dual-stream b canaries");

        CK(cudaStreamDestroy(st1));
        CK(cudaStreamDestroy(st2));
    }
}

__global__ void l2_flush_kernel(uint32_t* p, size_t n, uint32_t v) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        p[i] = v + static_cast<uint32_t>(i);
    }
}

void run_cold_l2_bench() {
    struct BenchShape {
        const char* label;
        int64_t M, N, K;
    };
    const BenchShape shapes[] = {
        {"T1 GDN in_proj      ", 1024, 12288, 2048},
        {"T2 o_proj           ", 1024, 2048,  4096},
        {"T3a GR down (N=256) ", 1024, 256,   8192},
        {"T3b GR down (N=260) ", 1024, 260,   8192},
        {"T4 sh_gate+sh_up    ", 1024, 1024,  2048},
        {"T5 QSA qkv          ", 1024, 4096,  2048},
        {"sh_down             ", 1024, 2048,  512},
    };

    const size_t l2_n = (96ull * 1024 * 1024) / sizeof(uint32_t);
    uint32_t* d_l2 = nullptr;
    CK(cudaMalloc(&d_l2, l2_n * sizeof(uint32_t)));
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    std::printf("\n=== Cold-L2 L1 Benchmark (legacy override=0 vs pipe_ada64 override=1, median of 9) ===\n");
    std::printf("  %-20s | shape             | base_ms | pipe_ms | base_T | pipe_T | speedup | bit_diffs\n", "Label");
    for (const auto& sh : shapes) {
        DeviceAct act;
        DeviceWt wt;
        act.init(sh.M, sh.K, static_cast<uint64_t>(sh.M * 31 + sh.N));
        wt.init(sh.N, sh.K, static_cast<uint64_t>(sh.N * 17 + sh.K));
        float* d_ref = nullptr;
        float* d_got = nullptr;
        const size_t out_bytes = static_cast<size_t>(sh.M) * static_cast<size_t>(sh.N) * sizeof(float);
        CK(cudaMalloc(&d_ref, out_bytes));
        CK(cudaMalloc(&d_got, out_bytes));
        q8::Segment s_ref{wt.d_codes, sh.N, wt.d_scales_t, d_ref, sh.N, 1.0f};
        q8::Segment s_got{wt.d_codes, sh.N, wt.d_scales_t, d_got, sh.N, 1.0f};

        q8::set_tile_hint(q8::TileHint::Auto);
        q8::prefill_q8_pipe_ada64_override(0);
        CHECK(q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr), sh.label);
        q8::prefill_q8_pipe_ada64_override(1);
        CHECK(q8::gemm_segmented(&s_got, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr), sh.label);
        CK(cudaDeviceSynchronize());

        std::vector<uint32_t> h_ref(out_bytes / 4), h_got(out_bytes / 4);
        CK(cudaMemcpy(h_ref.data(), d_ref, out_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_got, out_bytes, cudaMemcpyDeviceToHost));
        const size_t diffs = count_bit_diffs_u32(h_ref, h_got);
        CHECK(diffs == 0, "benchmark shape must be 0-ULP bit-exact");

        for (int w = 0; w < 3; ++w) {
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(w));
            q8::prefill_q8_pipe_ada64_override(0);
            (void) q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(w + 10));
            q8::prefill_q8_pipe_ada64_override(1);
            (void) q8::gemm_segmented(&s_got, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
        }
        CK(cudaDeviceSynchronize());

        constexpr int kReps = 9;
        std::vector<float> t_base(kReps), t_pipe(kReps);
        for (int r = 0; r < kReps; ++r) {
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(r * 2 + 1));
            q8::prefill_q8_pipe_ada64_override(0);
            CK(cudaEventRecord(e0));
            (void) q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&t_base[r], e0, e1));

            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(r * 2 + 2));
            q8::prefill_q8_pipe_ada64_override(1);
            CK(cudaEventRecord(e0));
            (void) q8::gemm_segmented(&s_got, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&t_pipe[r], e0, e1));
        }
        std::sort(t_base.begin(), t_base.end());
        std::sort(t_pipe.begin(), t_pipe.end());
        const float mb = t_base[kReps / 2];
        const float mp = t_pipe[kReps / 2];
        const double ops = 2.0 * static_cast<double>(sh.M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
        const double tb = (ops / (mb * 1e-3)) * 1e-12;
        const double tp = (ops / (mp * 1e-3)) * 1e-12;
        std::printf("  %-20s | %4lldx%5lldx%4lld | %7.4f | %7.4f | %6.1f | %6.1f | %+6.2f%% | %zu\n",
                    sh.label, static_cast<long long>(sh.M), static_cast<long long>(sh.N),
                    static_cast<long long>(sh.K), mb, mp, tb, tp, (mb / mp - 1.0) * 100.0, diffs);
        CK(cudaFree(d_ref));
        CK(cudaFree(d_got));
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(d_l2));
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    }

    test_pure_policy_matrix();
    test_tier_and_override_wiring();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1 || !q8::q8_tc_device_supported()) {
        std::printf("poly_prefill_q8_pipe_ada64_test: no SM80+ CUDA GPU (skipping GPU checks)\n");
        return g_failures ? 1 : 77;
    }

    // Run CUDA Graph capture safety FIRST so cold un-preloaded capture paths are genuinely cold!
    test_cuda_graph_capture_safety();
    test_0ulp_parity_and_fail_closed();
    if (run_bench) {
        run_cold_l2_bench();
    }

    q8::prefill_q8_pipe_ada64_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();
    topo_ns::set_cuda_autotune_override_for_test(-1);

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_prefill_q8_pipe_ada64_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_prefill_q8_pipe_ada64_test: PASS\n");
    return 0;
}
