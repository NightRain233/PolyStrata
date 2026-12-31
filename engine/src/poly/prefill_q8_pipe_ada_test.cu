// src/poly/prefill_q8_pipe_ada_test.cu - L1 correctness (0-ULP bit-exact), canary, CUDA Graph capture,
// policy, rollback, and Cold-L2 PB=2048/PB=3072 benchmark tests for prefill_q8_pipe_ada.
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "prefill_q8_pipe_ada.hpp"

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

void test_pure_policy_matrix() {
    using V = q8::PipeAdaVariant;
    using H = q8::TileHint;
    // Rows / K / tiles_128 boundaries
    CHECK(q8::pick_pipe_ada_variant(1535, 16, 2048, 101376, H::Auto) == V::None, "rows<1536 -> None");
    CHECK(q8::pick_pipe_ada_variant(0, 16, 2048, 101376, H::Auto) == V::None, "rows=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 0, 2048, 101376, H::Auto) == V::None, "tiles_128=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 16, 0, 101376, H::Auto) == V::None, "w_cols=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 16, 96, 101376, H::Auto) == V::None, "w_cols%64!=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 16, 2080, 101376, H::Auto) == V::None, "w_cols=2080 -> None");

    // TileHint::Tile64 always yields None so legacy 64x64 tests stay untouched
    CHECK(q8::pick_pipe_ada_variant(3072, 97, 2048, 101376, H::Tile64) == V::None, "Tile64 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 8, 2048, 101376, H::Tile64) == V::None, "Tile64 narrow -> None");

    // TileHint::Tile128 selects Pipe128x128Bk128 iff K%128==0 and opt-in SMEM fits
    CHECK(q8::pick_pipe_ada_variant(1536, 1, 2048, 71680, H::Tile128) == V::Pipe128x128Bk128,
          "Tile128 K%128==0 smem==71680 -> Pipe128");
    CHECK(q8::pick_pipe_ada_variant(1536, 16, 192, 101376, H::Tile128) == V::None,
          "Tile128 K%128!=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(1536, 16, 2048, 71679, H::Tile128) == V::None,
          "Tile128 smem<71680 -> None");

    // Auto policy: tiles_128 >= 16 -> Pipe64x128Bk64 (even with K%128==64 or 48 KiB SMEM!)
    CHECK(q8::pick_pipe_ada_variant(1536, 16, 192, 49152, H::Auto) == V::Pipe64x128Bk64,
          "Auto tiles>=16 K=192 smem=48K -> Pipe64x128Bk64");
    CHECK(q8::pick_pipe_ada_variant(2048, 97, 2048, 101376, H::Auto) == V::Pipe64x128Bk64,
          "Auto 2048x12352x2048 -> Pipe64x128Bk64");
    CHECK(q8::pick_pipe_ada_variant(3072, 16, 4096, 101376, H::Auto) == V::Pipe64x128Bk64,
          "Auto 3072x2048x4096 -> Pipe64x128Bk64");

    // Auto policy: 8 <= tiles_128 < 16 -> Pipe128x128Bk128 iff rows>=3072 && K%128==0 && smem>=71680
    CHECK(q8::pick_pipe_ada_variant(3072, 8, 2048, 71680, H::Auto) == V::Pipe128x128Bk128,
          "Auto 3072x1024x2048 -> Pipe128x128Bk128");
    CHECK(q8::pick_pipe_ada_variant(3072, 15, 2048, 101376, H::Auto) == V::Pipe128x128Bk128,
          "Auto tiles=15 rows=3072 -> Pipe128x128Bk128");
    CHECK(q8::pick_pipe_ada_variant(2048, 8, 2048, 101376, H::Auto) == V::None,
          "Auto tiles=8 rows=2048 -> None (avoids 128-CTA straggler wave on 114 SMs)");
    CHECK(q8::pick_pipe_ada_variant(3071, 8, 2048, 101376, H::Auto) == V::None,
          "Auto tiles=8 rows<3072 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 8, 192, 101376, H::Auto) == V::None,
          "Auto tiles=8 K%128!=0 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 8, 2048, 65536, H::Auto) == V::None,
          "Auto tiles=8 smem<71680 -> None");
    CHECK(q8::pick_pipe_ada_variant(3072, 7, 2048, 101376, H::Auto) == V::None,
          "Auto tiles<8 -> None");
}

void test_tier_and_override_wiring() {
    topo_ns::reset_active_cuda_tier_defaults();
    q8::prefill_q8_pipe_ada_override(-1);
    CHECK(!q8::prefill_q8_pipe_ada_enabled(), "virgin tier defaults -> disabled");

    topo_ns::CudaHwTopo t89{};
    t89.sm_major = 8;
    t89.sm_minor = 9;
    t89.sm_count = 114;
    t89.total_vram_bytes = uint64_t(24) << 30;
    t89.host_ram_bytes = uint64_t(64) << 30;
    t89.is_windows = false;
    t89.is_wddm = false;
    t89.cuda_runtime_ver = 12040;
    t89.cuda_driver_ver = 12040;
    topo_ns::CudaTierContext ctx{};
    ctx.all_cached = true;
    ctx.free_vram_bytes = uint64_t(6) << 30;

    const auto d_on = topo_ns::cuda_tier_defaults(t89, ctx, /*autotune_on=*/true);
    CHECK(d_on.cuda_q8_ldsm_pipe, "sm89-24g-linux-resident settled -> cuda_q8_ldsm_pipe=true");
    topo_ns::set_cuda_autotune_override_for_test(1);
    topo_ns::set_active_cuda_tier_defaults(d_on);
    CHECK(q8::prefill_q8_pipe_ada_enabled(), "active sm89-24g-linux-resident + autotune=1 -> enabled");

    // Atomic rollback via STRATA_CUDA_AUTOTUNE=0 (even while tier snapshot stays set)
    topo_ns::set_cuda_autotune_override_for_test(0);
    CHECK(!q8::prefill_q8_pipe_ada_enabled(), "cuda_autotune_enabled()==false must force disabled");
    topo_ns::set_cuda_autotune_override_for_test(1);
    CHECK(q8::prefill_q8_pipe_ada_enabled(), "restoring autotune=1 re-enables tier flag");

    const auto d_off = topo_ns::cuda_tier_defaults(t89, ctx, /*autotune_on=*/false);
    topo_ns::set_active_cuda_tier_defaults(d_off);
    CHECK(!q8::prefill_q8_pipe_ada_enabled(), "autotune=0 tier defaults -> disabled");

    // Explicit test override precedence
    q8::prefill_q8_pipe_ada_override(1);
    CHECK(q8::prefill_q8_pipe_ada_enabled(), "override(1) forces enabled");
    topo_ns::set_active_cuda_tier_defaults(d_on);
    q8::prefill_q8_pipe_ada_override(0);
    CHECK(!q8::prefill_q8_pipe_ada_enabled(), "override(0) forces disabled");
    q8::prefill_q8_pipe_ada_override(-1);
    CHECK(q8::prefill_q8_pipe_ada_enabled(), "override(-1) restores tier default");
    topo_ns::reset_active_cuda_tier_defaults();
    topo_ns::set_cuda_autotune_override_for_test(-1);
    CHECK(!q8::prefill_q8_pipe_ada_enabled(), "reset_active_cuda_tier_defaults restores disabled");
}

size_t count_bit_diffs_u32(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t diffs = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

size_t count_bit_diffs_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t diffs = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

// Run BEFORE any preload() or eager prefill_q8_pipe_ada_try() to test:
//  1. Cold un-preloaded capture of BOTH Pipe64x128Bk64 and Pipe128x128Bk128 fails closed (0 sticky error).
//  2. Concurrent call on stB while stA is in Global capture does NOT poison g_ptx80_ready / g_smem128_ready
//     (subsequent eager launches succeed with 0-ULP parity!).
//  3. Post-preload warm capture + replay of BOTH variants succeeds under ThreadLocal, Global, and Relaxed modes.
void test_cuda_graph_capture_safety() {
    cudaStream_t st = nullptr;
    cudaStream_t st_other = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st_other, cudaStreamNonBlocking));

    DeviceAct act1536, act3072;
    DeviceWt wt2048, wt1024;
    act1536.init(1536, 256, 0x1111ull);
    act3072.init(3072, 256, 0x2222ull);
    wt2048.init(2048, 256, 0x3333ull);
    wt1024.init(1024, 256, 0x4444ull);

    GuardedBuf dst_ref64, dst_ref128, dst_got;
    dst_ref64.alloc(size_t(1536) * 2048 * sizeof(float));
    dst_ref128.alloc(size_t(3072) * 1024 * sizeof(float));
    dst_got.alloc(size_t(3072) * 2048 * sizeof(float));

    // Reference outputs from legacy gemm_cpasync_kernel (override=0).
    q8::set_tile_hint(q8::TileHint::Auto);
    q8::prefill_q8_pipe_ada_override(0);
    q8::Segment s64_ref{wt2048.d_codes, 2048, wt2048.d_scales_t, static_cast<float*>(dst_ref64.ptr()), 2048, 1.0f};
    CHECK(q8::gemm_segmented(&s64_ref, 1, 256, act1536.d_act, 1536, q8::Epilogue::Store, st),
          "capture ref 64x128 legacy launch");
    q8::Segment s128_ref{wt1024.d_codes, 1024, wt1024.d_scales_t, static_cast<float*>(dst_ref128.ptr()), 1024, 1.0f};
    CHECK(q8::gemm_segmented(&s128_ref, 1, 256, act3072.d_act, 3072, q8::Epilogue::Store, st),
          "capture ref 128x128 legacy launch");
    CK(cudaStreamSynchronize(st));
    std::vector<uint32_t> h_ref64(size_t(1536) * 2048);
    std::vector<uint32_t> h_ref128(size_t(3072) * 1024);
    CK(cudaMemcpy(h_ref64.data(), dst_ref64.ptr(), h_ref64.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref128.data(), dst_ref128.ptr(), h_ref128.size() * 4, cudaMemcpyDeviceToHost));

    q8::prefill_q8_pipe_ada_override(1);
    q8::Segment s64_got = s64_ref;
    s64_got.dst = static_cast<float*>(dst_got.ptr());
    q8::Segment s128_got = s128_ref;
    s128_got.dst = static_cast<float*>(dst_got.ptr());

    // 1. Cold un-preloaded capture of Pipe64x128Bk64 MUST fail closed (PTX/binary >= 80 unverified).
    {
        cudaGraph_t g_cold = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool cold64_ok =
            q8::prefill_q8_pipe_ada_try(&s64_got, 1, 256, act1536.d_act, 1536, q8::Epilogue::Store, st);
        CK(cudaStreamEndCapture(st, &g_cold));
        CHECK(!cold64_ok, "cold un-preloaded capture of Pipe64x128Bk64 must fail-closed");
        CHECK(cudaGetLastError() == cudaSuccess, "cold capture 64x128 must leave zero sticky CUDA errors");
        CK(cudaGraphDestroy(g_cold));
    }

    // 2. Cold un-preloaded capture of Pipe128x128Bk128 MUST fail closed (0 sticky error).
    {
        cudaGraph_t g_cold = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool cold128_ok =
            q8::prefill_q8_pipe_ada_try(&s128_got, 1, 256, act3072.d_act, 3072, q8::Epilogue::Store, st);
        CK(cudaStreamEndCapture(st, &g_cold));
        CHECK(!cold128_ok, "cold un-preloaded capture of Pipe128x128Bk128 must fail-closed");
        CHECK(cudaGetLastError() == cudaSuccess, "cold capture 128x128 must leave zero sticky CUDA errors");
        CK(cudaGraphDestroy(g_cold));
    }

    // 3a. preload() during Global capture on a blocking stream hits cudaErrorStreamCaptureImplicit on stream 0:
    //     must clear error and NOT poison g_ptx80_ready / g_smem128_ready with -1.
    {
        cudaStream_t st_blk = nullptr;
        CK(cudaStreamCreate(&st_blk));
        cudaGraph_t g_blk = nullptr;
        CK(cudaStreamBeginCapture(st_blk, cudaStreamCaptureModeGlobal));
        q8::prefill_q8_pipe_ada_preload(-1);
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
    //     whether driver permits non-capturing stream launch (CUDA 12.4+) or rejects with capture error,
    //     it must leave zero sticky errors and NOT poison g_ptx80_ready / g_smem128_ready with -1.
    {
        GuardedBuf dst_other;
        dst_other.alloc(size_t(3072) * 1024 * sizeof(float));
        q8::Segment s128_other = s128_ref;
        s128_other.dst = static_cast<float*>(dst_other.ptr());

        cudaGraph_t g_glob = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool other_ok =
            q8::prefill_q8_pipe_ada_try(&s128_other, 1, 256, act3072.d_act, 3072, q8::Epilogue::Store, st_other);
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
            CHECK(count_bit_diffs_u32(h_ref128, h_other) == 0, "concurrent other-stream Pipe128 during Global capture 0-ULP");
            CHECK(dst_other.check_canaries("other_stream_global"), "concurrent other-stream canaries");
        }
        CHECK(cudaGetLastError() == cudaSuccess, "Global capture cleanup leaves zero sticky CUDA errors");

        // Subsequent eager launches (without calling preload()) MUST succeed, proving zero -1 cache poisoning!
        CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref64.size() * 4, st));
        CHECK(q8::prefill_q8_pipe_ada_try(&s64_got, 1, 256, act1536.d_act, 1536, q8::Epilogue::Store, st),
              "eager Pipe64x128Bk64 after Global capture must succeed (not poisoned)");
        CK(cudaStreamSynchronize(st));
        std::vector<uint32_t> h_got64(h_ref64.size());
        CK(cudaMemcpy(h_got64.data(), dst_got.ptr(), h_got64.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h_ref64, h_got64) == 0, "post-Global eager Pipe64x128Bk64 0-ULP");

        CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref128.size() * 4, st));
        CHECK(q8::prefill_q8_pipe_ada_try(&s128_got, 1, 256, act3072.d_act, 3072, q8::Epilogue::Store, st),
              "eager Pipe128x128Bk128 after Global capture must succeed (not poisoned)");
        CK(cudaStreamSynchronize(st));
        std::vector<uint32_t> h_got128(h_ref128.size());
        CK(cudaMemcpy(h_got128.data(), dst_got.ptr(), h_got128.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h_ref128, h_got128) == 0, "post-Global eager Pipe128x128Bk128 0-ULP");
    }

    // 4. Preload + warm capture & replay of BOTH variants under ThreadLocal, Global, and Relaxed modes!
    q8::prefill_q8_pipe_ada_preload(-1);
    CHECK(cudaGetLastError() == cudaSuccess, "prefill_q8_pipe_ada_preload must succeed cleanly");

    const cudaStreamCaptureMode kModes[3] = {
        cudaStreamCaptureModeThreadLocal,
        cudaStreamCaptureModeGlobal,
        cudaStreamCaptureModeRelaxed,
    };
    const char* const kModeNames[3] = {"ThreadLocal", "Global", "Relaxed"};
    for (int m = 0; m < 3; ++m) {
        // Pipe64x128Bk64
        {
            CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref64.size() * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            CK(cudaStreamBeginCapture(st, kModes[m]));
            const bool ok =
                q8::prefill_q8_pipe_ada_try(&s64_got, 1, 256, act1536.d_act, 1536, q8::Epilogue::Store, st);
            CK(cudaStreamEndCapture(st, &g));
            CHECK(ok, kModeNames[m]);
            CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            std::vector<uint32_t> h_got(h_ref64.size());
            CK(cudaMemcpy(h_got.data(), dst_got.ptr(), h_got.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(count_bit_diffs_u32(h_ref64, h_got) == 0, "warm-captured Pipe64x128Bk64 0-ULP");
            CHECK(dst_got.check_canaries(kModeNames[m]), "warm-captured Pipe64x128Bk64 canaries");
            CK(cudaGraphExecDestroy(e));
            CK(cudaGraphDestroy(g));
        }
        // Pipe128x128Bk128
        {
            CK(cudaMemsetAsync(dst_got.ptr(), 0x7f, h_ref128.size() * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            CK(cudaStreamBeginCapture(st, kModes[m]));
            const bool ok =
                q8::prefill_q8_pipe_ada_try(&s128_got, 1, 256, act3072.d_act, 3072, q8::Epilogue::Store, st);
            CK(cudaStreamEndCapture(st, &g));
            CHECK(ok, kModeNames[m]);
            CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            std::vector<uint32_t> h_got(h_ref128.size());
            CK(cudaMemcpy(h_got.data(), dst_got.ptr(), h_got.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(count_bit_diffs_u32(h_ref128, h_got) == 0, "warm-captured Pipe128x128Bk128 0-ULP");
            CHECK(dst_got.check_canaries(kModeNames[m]), "warm-captured Pipe128x128Bk128 canaries");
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
    q8::prefill_q8_pipe_ada_override(0);
    CHECK(q8::gemm_segmented(seg_ref, nseg, w_cols, act.d_act, ntok, base_epi, nullptr), name);
    CK(cudaDeviceSynchronize());

    q8::prefill_q8_pipe_ada_override(1);
    const bool hit = q8::prefill_q8_pipe_ada_try(seg_got, nseg, w_cols, act.d_act, ntok, base_epi, nullptr);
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
            std::vector<uint16_t> h0(bytes / 2), h1(bytes / 2);
            CK(cudaMemcpy(h0.data(), ref_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), got_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs_u16(h0, h1);
            if (diffs != 0) {
                std::fprintf(stderr, "0-ULP BF16 FAIL (%s seg %d): bit_diffs=%zu\n", name, i, diffs);
                ++g_failures;
            }
        } else {
            std::vector<uint32_t> h0(bytes / 4), h1(bytes / 4);
            CK(cudaMemcpy(h0.data(), ref_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), got_bufs[i].ptr(), bytes, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs_u32(h0, h1);
            if (diffs != 0) {
                std::fprintf(stderr, "0-ULP FP32 FAIL (%s seg %d): bit_diffs=%zu\n", name, i, diffs);
                ++g_failures;
            }
        }
        if (d_gates[i]) cudaFree(d_gates[i]);
    }
    q8::set_tile_hint(q8::TileHint::Auto);
}

void test_0ulp_parity_and_fail_closed() {
    // 1. Pipe64x128Bk64: all 3 epilogues, odd rows/s.rows/ld_dst, K%128==64, out_scale, row_gate, multi-seg
    run_parity_case("pipe64_store_odd_k192", 1537, 192, q8::Epilogue::Store,
                    {{2051, 2061, 0.375f, true, -1}}, q8::TileHint::Auto, true, 0x101ull);
    run_parity_case("pipe64_add_odd_k512", 2049, 512, q8::Epilogue::Add,
                    {{2053, 2055, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x102ull);
    run_parity_case("pipe64_bf16_odd_k256", 3071, 256, q8::Epilogue::StoreBF16,
                    {{2049, 2053, 0.875f, true, -1}}, q8::TileHint::Auto, true, 0x103ull);
    run_parity_case("pipe64_3seg_mixed_epi", 1539, 320, q8::Epilogue::Store,
                    {
                        {1025, 1029, 0.5f, true, static_cast<int>(q8::Epilogue::Store)},
                        {1027, 1031, 1.0f, false, static_cast<int>(q8::Epilogue::Add)},
                        {513, 517, 0.25f, true, static_cast<int>(q8::Epilogue::StoreBF16)},
                    },
                    q8::TileHint::Auto, true, 0x104ull);

    // 2. Pipe128x128Bk128: all 3 epilogues, odd rows/s.rows/ld_dst, out_scale, row_gate, 2-seg mixed
    run_parity_case("pipe128_store_odd_rows", 3073, 256, q8::Epilogue::Store,
                    {{1025, 1031, 0.625f, true, -1}}, q8::TileHint::Auto, true, 0x201ull);
    run_parity_case("pipe128_add_odd_rows", 3072, 512, q8::Epilogue::Add,
                    {{1024, 1028, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x202ull);
    run_parity_case("pipe128_bf16_odd_rows", 3075, 384, q8::Epilogue::StoreBF16,
                    {{1027, 1029, 1.25f, true, -1}}, q8::TileHint::Auto, true, 0x203ull);
    run_parity_case("pipe128_2seg_mixed_epi", 3077, 256, q8::Epilogue::Store,
                    {
                        {513, 519, 0.75f, true, static_cast<int>(q8::Epilogue::Add)},
                        {515, 521, 1.0f, false, static_cast<int>(q8::Epilogue::StoreBF16)},
                    },
                    q8::TileHint::Auto, true, 0x204ull);
    // Narrow rows=2048 tiles_128=8 must intentionally fall back to legacy 64x64 (zero straggler regression)
    run_parity_case("narrow_2048_fallback", 2048, 256, q8::Epilogue::Store,
                    {{1024, 1024, 1.0f, false, -1}}, q8::TileHint::Auto, false, 0x205ull);

    // 3. Single K-tile edges (K=64 for Pipe64x128Bk64, K=128 for Pipe128x128Bk128) and Tile128 s.rows=1 (< G)
    run_parity_case("pipe64_single_ktile_k64", 1536, 64, q8::Epilogue::Store,
                    {{2048, 2048, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x251ull);
    run_parity_case("pipe128_single_ktile_k128", 3072, 128, q8::Epilogue::Store,
                    {{1024, 1024, 1.0f, false, -1}}, q8::TileHint::Auto, true, 0x252ull);
    run_parity_case("pipe128_hint_single_row_lt_G", 1536, 128, q8::Epilogue::Store,
                    {{1, 1, 0.5f, true, -1}}, q8::TileHint::Tile128, true, 0x253ull);

    // 4. TileHint::Tile64 must fall back (expect_pipe_hit=false) and still produce 0-ULP output via legacy
    run_parity_case("tile64_hint_fallback", 2048, 256, q8::Epilogue::Store,
                    {{2048, 2048, 1.0f, false, -1}}, q8::TileHint::Tile64, false, 0x301ull);

    // 5. Fail-closed checks: unaligned pointers, K%64!=0, rows<1536, nseg=0, and int32 overflow boundaries
    DeviceAct act;
    DeviceWt wt;
    act.init(2048, 256, 0x401ull);
    wt.init(2048, 256, 0x402ull);
    GuardedBuf dst;
    dst.alloc(size_t(2048) * 2048 * sizeof(float));
    q8::prefill_q8_pipe_ada_override(1);
    q8::Segment s{wt.d_codes, 2048, wt.d_scales_t, static_cast<float*>(dst.ptr()), 2048, 1.0f};
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 0, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr), "nseg=0 fail-closed");
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 1, 96, act.d_act, 2048, q8::Epilogue::Store, nullptr), "K=96 fail-closed");
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 1, 256, act.d_act, 1024, q8::Epilogue::Store, nullptr), "rows=1024 fail-closed");
    const void* unaligned_act = static_cast<const uint8_t*>(act.d_act) + 4;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 1, 256, unaligned_act, 2048, q8::Epilogue::Store, nullptr),
          "unaligned act fail-closed");
    q8::Segment s_bad_w = s;
    s_bad_w.w = wt.d_codes + 4;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s_bad_w, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr),
          "unaligned w fail-closed");
    q8::Segment s_bad_sc = s;
    s_bad_sc.w_scales_t = wt.d_scales_t + 2;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s_bad_sc, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr),
          "unaligned w_scales_t fail-closed");
    // Signed 32-bit overflow boundaries
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 1, 256, act.d_act, static_cast<int64_t>(INT_MAX), q8::Epilogue::Store, nullptr),
          "rows=INT_MAX overflow fail-closed");
    CHECK(!q8::prefill_q8_pipe_ada_try(&s, 1, 256, act.d_act, static_cast<int64_t>(INT_MAX) - 126, q8::Epilogue::Store, nullptr),
          "rows=INT_MAX-126 overflow fail-closed");
    q8::Segment s_ovf_rows = s;
    s_ovf_rows.rows = static_cast<int64_t>(INT_MAX);
    s_ovf_rows.ld_dst = s_ovf_rows.rows;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s_ovf_rows, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr),
          "s.rows=INT_MAX overflow fail-closed");
    s_ovf_rows.rows = static_cast<int64_t>(INT_MAX) - 126;
    s_ovf_rows.ld_dst = s_ovf_rows.rows;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s_ovf_rows, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr),
          "s.rows=INT_MAX-126 overflow fail-closed");
    q8::Segment s_ovf_grid = s;
    s_ovf_grid.rows = 1000000000LL;
    s_ovf_grid.ld_dst = s_ovf_grid.rows;
    CHECK(!q8::prefill_q8_pipe_ada_try(&s_ovf_grid, 1, 256, act.d_act, 1000000000LL, q8::Epilogue::Store, nullptr),
          "tok_tiles*total_tiles>INT_MAX overflow fail-closed");
    CHECK(cudaGetLastError() == cudaSuccess, "fail-closed checks leave zero sticky CUDA errors");

    // 6. Tier-driven E2E dispatch via gemm_segmented() with override(-1) + sm89-24g-linux-resident active defaults
    {
        topo_ns::CudaHwTopo t89{};
        t89.sm_major = 8;
        t89.sm_minor = 9;
        t89.sm_count = 114;
        t89.total_vram_bytes = uint64_t(24) << 30;
        t89.host_ram_bytes = uint64_t(64) << 30;
        t89.is_windows = false;
        t89.is_wddm = false;
        t89.cuda_runtime_ver = 12040;
        t89.cuda_driver_ver = 12040;
        topo_ns::CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = uint64_t(6) << 30;
        const auto d_sm89_res = topo_ns::cuda_tier_defaults(t89, ctx, /*autotune_on=*/true);

        GuardedBuf dst_ref, dst_tier;
        dst_ref.alloc(size_t(2048) * 2048 * sizeof(float));
        dst_tier.alloc(size_t(2048) * 2048 * sizeof(float));
        q8::Segment sr{wt.d_codes, 2048, wt.d_scales_t, static_cast<float*>(dst_ref.ptr()), 2048, 1.0f};
        q8::Segment st_seg{wt.d_codes, 2048, wt.d_scales_t, static_cast<float*>(dst_tier.ptr()), 2048, 1.0f};

        q8::prefill_q8_pipe_ada_override(0);
        CHECK(q8::gemm_segmented(&sr, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr), "tier E2E ref");
        CK(cudaDeviceSynchronize());

        q8::prefill_q8_pipe_ada_override(-1);
        topo_ns::set_cuda_autotune_override_for_test(1);
        topo_ns::set_active_cuda_tier_defaults(d_sm89_res);
        CHECK(q8::prefill_q8_pipe_ada_enabled(), "tier-driven override(-1) must enable pipe_ada on sm89-24g-res");
        CHECK(q8::gemm_segmented(&st_seg, 1, 256, act.d_act, 2048, q8::Epilogue::Store, nullptr),
              "tier-driven E2E gemm_segmented");
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> h0(size_t(2048) * 2048), h1(size_t(2048) * 2048);
        CK(cudaMemcpy(h0.data(), dst_ref.ptr(), h0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), dst_tier.ptr(), h1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(h0, h1) == 0, "tier-driven E2E gemm_segmented 0-ULP");
        CHECK(dst_tier.check_canaries("tier_e2e"), "tier-driven E2E canaries");
        topo_ns::reset_active_cuda_tier_defaults();
        topo_ns::set_cuda_autotune_override_for_test(-1);
    }

    // 7. Dual-stream concurrent launch: Pipe64x128Bk64 on st1 + Pipe128x128Bk128 on st2 concurrently
    {
        cudaStream_t st1 = nullptr, st2 = nullptr;
        CK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));

        DeviceAct act_a, act_b;
        DeviceWt wt_a, wt_b;
        act_a.init(1537, 256, 0x501ull);
        wt_a.init(2049, 256, 0x502ull);
        act_b.init(3073, 256, 0x503ull);
        wt_b.init(1025, 256, 0x504ull);

        GuardedBuf ref_a, got_a, ref_b, got_b;
        ref_a.alloc(size_t(1537) * 2049 * sizeof(float));
        got_a.alloc(size_t(1537) * 2049 * sizeof(float));
        ref_b.alloc(size_t(3073) * 1025 * sizeof(float));
        got_b.alloc(size_t(3073) * 1025 * sizeof(float));

        q8::Segment s_ra{wt_a.d_codes, 2049, wt_a.d_scales_t, static_cast<float*>(ref_a.ptr()), 2049, 1.0f};
        q8::Segment s_ga{wt_a.d_codes, 2049, wt_a.d_scales_t, static_cast<float*>(got_a.ptr()), 2049, 1.0f};
        q8::Segment s_rb{wt_b.d_codes, 1025, wt_b.d_scales_t, static_cast<float*>(ref_b.ptr()), 1025, 1.0f};
        q8::Segment s_gb{wt_b.d_codes, 1025, wt_b.d_scales_t, static_cast<float*>(got_b.ptr()), 1025, 1.0f};

        q8::prefill_q8_pipe_ada_override(0);
        CHECK(q8::gemm_segmented(&s_ra, 1, 256, act_a.d_act, 1537, q8::Epilogue::Store, st1), "dual ref a");
        CHECK(q8::gemm_segmented(&s_rb, 1, 256, act_b.d_act, 3073, q8::Epilogue::Store, st2), "dual ref b");
        CK(cudaStreamSynchronize(st1));
        CK(cudaStreamSynchronize(st2));

        q8::prefill_q8_pipe_ada_override(1);
        CHECK(q8::prefill_q8_pipe_ada_try(&s_ga, 1, 256, act_a.d_act, 1537, q8::Epilogue::Store, st1),
              "dual concurrent pipe64 launch");
        CHECK(q8::prefill_q8_pipe_ada_try(&s_gb, 1, 256, act_b.d_act, 3073, q8::Epilogue::Store, st2),
              "dual concurrent pipe128 launch");
        CK(cudaStreamSynchronize(st1));
        CK(cudaStreamSynchronize(st2));

        std::vector<uint32_t> hra(size_t(1537) * 2049), hga(size_t(1537) * 2049);
        std::vector<uint32_t> hrb(size_t(3073) * 1025), hgb(size_t(3073) * 1025);
        CK(cudaMemcpy(hra.data(), ref_a.ptr(), hra.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hga.data(), got_a.ptr(), hga.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hrb.data(), ref_b.ptr(), hrb.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hgb.data(), got_b.ptr(), hgb.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(count_bit_diffs_u32(hra, hga) == 0, "dual-stream concurrent Pipe64x128Bk64 0-ULP");
        CHECK(count_bit_diffs_u32(hrb, hgb) == 0, "dual-stream concurrent Pipe128x128Bk128 0-ULP");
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
        {"PB=2048 GDN wqkv+wz+ba", 2048, 12352, 2048},
        {"PB=2048 Dense o_proj  ", 2048, 2048, 4096},
        {"PB=2048 shexp_gu      ", 2048, 1024, 2048},
        {"PB=3072 GDN wqkv+wz+ba", 3072, 12352, 2048},
        {"PB=3072 Dense o_proj  ", 3072, 2048, 4096},
        {"PB=3072 shexp_gu      ", 3072, 1024, 2048},
    };

    const size_t l2_n = (96ull * 1024 * 1024) / sizeof(uint32_t);
    uint32_t* d_l2 = nullptr;
    CK(cudaMalloc(&d_l2, l2_n * sizeof(uint32_t)));
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    std::printf("\n=== Cold-L2 L1 Benchmark (legacy override=0 vs pipe_ada override=1, median of 9) ===\n");
    std::printf("  %-22s | shape             | base_ms | pipe_ms | base_T | pipe_T | speedup | bit_diffs\n", "Label");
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
        q8::prefill_q8_pipe_ada_override(0);
        CHECK(q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr), sh.label);
        q8::prefill_q8_pipe_ada_override(1);
        CHECK(q8::gemm_segmented(&s_got, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr), sh.label);
        CK(cudaDeviceSynchronize());

        std::vector<uint32_t> h_ref(out_bytes / 4), h_got(out_bytes / 4);
        CK(cudaMemcpy(h_ref.data(), d_ref, out_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_got, out_bytes, cudaMemcpyDeviceToHost));
        const size_t diffs = count_bit_diffs_u32(h_ref, h_got);
        CHECK(diffs == 0, "benchmark shape must be 0-ULP bit-exact");

        // Warmup
        for (int w = 0; w < 3; ++w) {
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(w));
            q8::prefill_q8_pipe_ada_override(0);
            (void) q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(w + 10));
            q8::prefill_q8_pipe_ada_override(1);
            (void) q8::gemm_segmented(&s_got, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
        }
        CK(cudaDeviceSynchronize());

        constexpr int kReps = 9;
        std::vector<float> t_base(kReps), t_pipe(kReps);
        for (int r = 0; r < kReps; ++r) {
            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(r * 2 + 1));
            q8::prefill_q8_pipe_ada_override(0);
            CK(cudaEventRecord(e0));
            (void) q8::gemm_segmented(&s_ref, 1, sh.K, act.d_act, sh.M, q8::Epilogue::Store, nullptr);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&t_base[r], e0, e1));

            l2_flush_kernel<<<256, 256>>>(d_l2, l2_n, static_cast<uint32_t>(r * 2 + 2));
            q8::prefill_q8_pipe_ada_override(1);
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
        std::printf("  %-22s | %4lldx%5lldx%4lld | %7.4f | %7.4f | %6.1f | %6.1f | %+6.2f%% | %zu\n",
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
        std::printf("poly_prefill_q8_pipe_ada_test: no SM80+ CUDA GPU (skipping GPU checks)\n");
        return g_failures ? 1 : 77;
    }

    // Run CUDA Graph capture safety FIRST so cold un-preloaded capture paths are genuinely cold!
    test_cuda_graph_capture_safety();
    test_0ulp_parity_and_fail_closed();
    if (run_bench) {
        run_cold_l2_bench();
    }

    q8::prefill_q8_pipe_ada_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();
    topo_ns::set_cuda_autotune_override_for_test(-1);

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_prefill_q8_pipe_ada_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_prefill_q8_pipe_ada_test: PASS\n");
    return 0;
}
