// metal/src/poly/dense_a10_muse_q4k.cpp - Apple10 Metal 4 Muse Q4_K Super-Block Hoist,
// Wide-M (rows 17..64), and TileQ4K_N16 Wave 3 & Wave 4 GEMM + Fused Gate+Up+SwiGLU.
// Compiled lazily on Apple10 Metal 4; allocates 0 bytes and compiles 0 pipelines when OFF.
#include "dense_a10.hpp"
#include "dense_a10_q4k_hoist_msl.hpp"
#include "dense_a10_q4k_n16_esg4_msl.hpp"
#include "dense_a10_q4k_n16_msl.hpp"
#include "dense_a10_q4k_wide_msl.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kQ4kHoistLibName = "poly_dense_a10_q4k_hoist";
constexpr const char* kQ4kHoistM5uLibName = "poly_dense_a10_q4k_hoist_m5u";
constexpr const char* kQ4kWideLibName = "poly_dense_a10_q4k_wide";
constexpr const char* kQ4kN16LibName = "poly_dense_a10_q4k_n16";
constexpr const char* kQ4kN16W4LibName = "poly_dense_a10_q4k_n16_w4";
constexpr const char* kQ4kN16Esg4LibName = "poly_dense_a10_q4k_n16_esg4";
constexpr int kQ4kHoistMaxNi = 32768;
static_assert(kQ4kHoistMaxNi == kPlanarQ4kN16MaxNi, "TileQ4K_N16 max n_in must match kQ4kHoistMaxNi");
constexpr size_t kQ4kWideXhBytes = 16ULL * size_t(kQ4kHoistMaxNi) * 2ULL;                        // 1 MiB (rows<=16, ni<=32768)
constexpr size_t kQ4kWideM64MainBytes = 64ULL * 8192ULL * 2ULL;                                 // 1.0 MiB (rows<=64, ni<=8192)
constexpr size_t kQ4kWideM64FfnBytes  = 64ULL * 20480ULL * 2ULL;                                // 2.5 MiB (rows<=64, ni<=20480)
constexpr size_t kQ4kSuffixMainBytes  = 384ULL * 8192ULL * 2ULL;                                // 6.0 MiB (rows 65..384, ni<=8192, lazy Pro 64G+ only)

std::atomic<int> g_override_q4k_hoist{-1};
std::atomic<bool> g_q4k_hoist_ready_probed{false};
std::atomic<int> g_override_q4k_wide{-1};
std::atomic<bool> g_q4k_wide_pipelines_probed{false};
std::atomic<int> g_override_muse_q4k_w4{-1};
std::atomic<bool> g_q4k_n16_w4_pipelines_probed{false};
std::atomic<bool> g_q4k_n16_esg4_pipelines_probed{false};
std::atomic<int> g_override_q4k_m5u{-1};

bool dense_a10_q4k_hoist_flag_on_impl() noexcept {
    const int ov = g_override_q4k_hoist.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::metal_tier_defaults_now().muse_q4k_mpp;
}

bool dense_a10_q4k_m5u_flag_on_impl() noexcept {
    const int ov = g_override_q4k_m5u.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::metal_tier_defaults_now().muse_q4k_m5u;
}

bool dense_a10_q4k_wide_flag_on_impl() noexcept {
    const int ov = g_override_q4k_wide.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::metal_tier_defaults_now().muse_q4k_wide;
}

bool muse_q4k_w4_flag_on_impl() noexcept {
    const int ov = g_override_muse_q4k_w4.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = strata::poly::env::env_tri("STRATA_METAL_MUSE_Q4K_W4");
    if (env >= 0) return env != 0;
    if (metal_detail::metal_force_m3_enabled()) return false;
    return metal_detail::metal_tier_defaults_now().muse_q4k_w4;
}

constexpr const char* kQ4kHoistCoop16Kernel      = "poly_a10_q4k_hoist_coop_16_k4";
constexpr const char* kQ4kHoistCoop16K8Kernel    = "poly_a10_q4k_hoist_coop_16_k8";
constexpr const char* kQ4kHoistCoop16K64K4Kernel = "poly_a10_q4k_hoist_coop_16_k64_k4";
constexpr const char* kQ4kHoistCoop16K64K8Kernel = "poly_a10_q4k_hoist_coop_16_k64_k8";
constexpr const char* kQ4kHoistTgsm16Kernel      = "poly_a10_q4k_hoist_tgsm_16_k4";
constexpr const char* kQ4kHoistTgsm32Kernel      = "poly_a10_q4k_hoist_tgsm_32_k4";
constexpr const char* kQ4kHoistGuSwigluKernel    = "poly_a10_q4k_hoist_gu_swiglu_coop_16_kh4";

constexpr const char* kQ4kWideTgsm32x16K4Kernel  = "poly_a10_q4k_wide_tgsm_32x16_k4";
constexpr const char* kQ4kWideTgsm32x16K8Kernel  = "poly_a10_q4k_wide_tgsm_32x16_k8";
constexpr const char* kQ4kWideTgsm64x16K4Kernel  = "poly_a10_q4k_wide_tgsm_64x16_k4";
constexpr const char* kQ4kWideTgsm32x32K4Kernel  = "poly_a10_q4k_wide_tgsm_32x32_k4";
constexpr const char* kQ4kWideGuSwiglu32x16Kernel = "poly_a10_q4k_wide_gu_swiglu_32x16_kh4";
constexpr const char* kQ4kWideRw32x16K64K4Kernel = "poly_a10_q4k_wide_rw_32x16_k64_k4";
constexpr const char* kQ4kWideRw32x32K32K4Kernel = "poly_a10_q4k_wide_rw_32x32_k32_k4";
constexpr const char* kQ4kWideRw64x16K64K4Kernel = "poly_a10_q4k_wide_rw_64x16_k64_k4";

constexpr const char* kQ4kN16M1K4Kernel          = "poly_a10_q4k_n16_m1_k4";
constexpr const char* kQ4kN16M1K8Kernel          = "poly_a10_q4k_n16_m1_k8";
constexpr const char* kQ4kN16GuSwigluM1Kernel    = "poly_a10_q4k_n16_gu_swiglu_m1_kh4";
constexpr const char* kQ4kN16Rw16x16K64K4Kernel  = "poly_a10_q4k_n16_rw_16x16_k64_k4";
constexpr const char* kQ4kN16Rw16x16K64K8Kernel  = "poly_a10_q4k_n16_rw_16x16_k64_k8";
constexpr const char* kQ4kN16Rw32x16K64K4Kernel  = "poly_a10_q4k_n16_rw_32x16_k64_k4";
constexpr const char* kQ4kN16Rw32x16K64K8Kernel  = "poly_a10_q4k_n16_rw_32x16_k64_k8";
constexpr const char* kQ4kN16Rw64x16K64K4Kernel  = "poly_a10_q4k_n16_rw_64x16_k64_k4";
constexpr const char* kQ4kN16GuSwiglu16x16Kernel = "poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh4";
constexpr const char* kQ4kN16GuSwiglu32x16Kernel = "poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh4";
constexpr const char* kQ4kN16DqToF16Kernel       = "poly_dq_q4_k_n16_to_f16";

// Wave 4 validated fast-path TileQ4K_N16 kernels (lazy lib poly_dense_a10_q4k_n16_w4)
constexpr const char* kQ4kN16Rw16x16K64K2Kernel      = "poly_a10_q4k_n16_rw_16x16_k64_k2";
constexpr const char* kQ4kN16Rw16x16K64K4FastKernel  = "poly_a10_q4k_n16_rw_16x16_k64_k4_fast";
constexpr const char* kQ4kN16Rw16x16K64K6FastKernel  = "poly_a10_q4k_n16_rw_16x16_k64_k6_fast";
constexpr const char* kQ4kN16Rw16x16K64K8FastKernel  = "poly_a10_q4k_n16_rw_16x16_k64_k8_fast";
constexpr const char* kQ4kN16Rw16x16K64K8MagicKernel = "poly_a10_q4k_n16_rw_16x16_k64_k8_magic";
constexpr const char* kQ4kN16Rw32x16K64K2Kernel      = "poly_a10_q4k_n16_rw_32x16_k64_k2";
constexpr const char* kQ4kN16Rw32x16K64K4FastKernel  = "poly_a10_q4k_n16_rw_32x16_k64_k4_fast";
constexpr const char* kQ4kN16Rw32x16K64K6FastKernel  = "poly_a10_q4k_n16_rw_32x16_k64_k6_fast";
constexpr const char* kQ4kN16Gu16x16K64Kh2Kernel     = "poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh2";
constexpr const char* kQ4kN16Gu16x16K64Kh4FastKernel = "poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh4_fast";
constexpr const char* kQ4kN16Gu32x16K64Kh2Kernel     = "poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh2";
constexpr const char* kQ4kN16Gu32x16K64Kh3Kernel     = "poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh3";
constexpr const char* kQ4kN16W4Probe16Kernel         = "poly_a10_q4k_n16_w4_probe_16";
constexpr const char* kQ4kN16W4Probe32Kernel         = "poly_a10_q4k_n16_w4_probe_32";

// Apple10 Pro 64G+ multi-m_tile esg<4> BK=128 TileQ4K_N16 kernels (lazy lib poly_dense_a10_q4k_n16_esg4)
constexpr const char* kQ4kN16Esg432x64K128Kernel     = "poly_a10_q4k_n16_esg4_32x64_k128";
constexpr const char* kQ4kN16Esg464x64K128Kernel     = "poly_a10_q4k_n16_esg4_64x64_k128";
constexpr const char* kQ4kN16GuEsg432x32K128Kernel   = "poly_a10_q4k_n16_gu_esg4_32x32_k128";
constexpr const char* kQ4kN16GuEsg464x32K128Kernel   = "poly_a10_q4k_n16_gu_esg4_64x32_k128";

bool dense_a10_q4k_n16_w4_pipelines_ready() noexcept {
    static const bool ok = [] {
        g_q4k_n16_w4_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const char* src = metal_detail::kDenseA10Q4kN16W4Msl;
            struct Spec { const char* name; uint32_t min_threads; };
            static constexpr Spec kSpecs[] = {
                {kQ4kN16Rw16x16K64K2Kernel,       64u},
                {kQ4kN16Rw16x16K64K4FastKernel,  128u},
                {kQ4kN16Rw16x16K64K6FastKernel,  192u},
                {kQ4kN16Rw16x16K64K8FastKernel,  256u},
                {kQ4kN16Rw16x16K64K8MagicKernel, 256u},
                {kQ4kN16Rw32x16K64K2Kernel,       64u},
                {kQ4kN16Rw32x16K64K4FastKernel,  128u},
                {kQ4kN16Rw32x16K64K6FastKernel,  192u},
                {kQ4kN16Gu16x16K64Kh2Kernel,     128u},
                {kQ4kN16Gu16x16K64Kh4FastKernel, 256u},
                {kQ4kN16Gu32x16K64Kh2Kernel,     128u},
                {kQ4kN16Gu32x16K64Kh3Kernel,     192u},
            };
            for (const auto& sp : kSpecs) {
                auto* pipe = strata::poly::metal_detail::pipeline(
                    kQ4kN16W4LibName, src, sp.name, err, /*fast_math=*/true);
                if (!pipe || gpu::metal::max_threads(pipe) < sp.min_threads) {
                    return false;
                }
            }
            MTL::ComputePipelineState* probe_pipes[2] = {
                strata::poly::metal_detail::pipeline(kQ4kN16W4LibName, src, kQ4kN16W4Probe16Kernel, err, /*fast_math=*/true),
                strata::poly::metal_detail::pipeline(kQ4kN16W4LibName, src, kQ4kN16W4Probe32Kernel, err, /*fast_math=*/true),
            };
            if (!probe_pipes[0] || gpu::metal::max_threads(probe_pipes[0]) < 32u ||
                !probe_pipes[1] || gpu::metal::max_threads(probe_pipes[1]) < 32u) {
                return false;
            }

            // Process-lifetime RAII buffer: never call free_device() mid-process (synchronize_all doorbell deadlock).
            struct W4ProbeBuf {
                void* ptr = nullptr;
                explicit W4ProbeBuf(size_t bytes) {
                    if (gpu::malloc_device_raw(&ptr, bytes) != gpu::kSuccess) ptr = nullptr;
                }
                ~W4ProbeBuf() {
                    if (ptr) {
                        gpu::device_synchronize();
                        gpu::free_device(ptr);
                    }
                }
            };
            constexpr size_t kProbeBytes = 64u;
            static W4ProbeBuf probe_buf(kProbeBytes);
            if (!probe_buf.ptr) return false;

            gpu::Stream st = nullptr;
            if (gpu::stream_create(&st) != gpu::kSuccess || !st) return false;
            struct ScopedStream {
                gpu::Stream s = nullptr;
                ~ScopedStream() {
                    if (s) gpu::stream_destroy(s);
                }
            } st_guard{st};

            struct DenseA10Q4kN16W4ProbeArgs {
                void* out;
                uint32_t pad0;
                uint32_t pad1;
            };
            static_assert(sizeof(DenseA10Q4kN16W4ProbeArgs) == 16, "DenseA10Q4kN16W4ProbeArgs size mismatch");

            const void* ptrs[1] = {probe_buf.ptr};
            const gpu::metal::Access modes[1] = {gpu::metal::Access::W};
            const size_t sizes[1] = {kProbeBytes};
            for (int p = 0; p < 2; ++p) {
                uint32_t host_flag = 0u;
                DenseA10Q4kN16W4ProbeArgs pa{probe_buf.ptr, 0u, 0u};
                if (gpu::memset_async(probe_buf.ptr, 0, kProbeBytes, st) != gpu::kSuccess ||
                    gpu::metal::dispatch(st, probe_pipes[p], &pa, sizeof(pa),
                                         {1u, 1u, 1u}, {32u, 1u, 1u}, 0u,
                                         {ptrs, 1u, true, nullptr, modes, sizes}) != gpu::kSuccess ||
                    gpu::memcpy_async(&host_flag, probe_buf.ptr, sizeof(host_flag),
                                      gpu::kDeviceToHost, st) != gpu::kSuccess ||
                    gpu::stream_synchronize(st) != gpu::kSuccess) {
                    return false;
                }
                if (host_flag != 1u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool dense_a10_q4k_wide_ready() noexcept {
    static const bool ok = [] {
        g_q4k_wide_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const char* src = metal_detail::kDenseA10Q4kWideMsl;
            auto* p0 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideTgsm32x16K4Kernel, err, /*fast_math=*/true);
            auto* p1 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideTgsm32x16K8Kernel, err, /*fast_math=*/true);
            auto* p2 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideTgsm64x16K4Kernel, err, /*fast_math=*/true);
            auto* p3 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideTgsm32x32K4Kernel, err, /*fast_math=*/true);
            auto* p4 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideGuSwiglu32x16Kernel, err, /*fast_math=*/true);
            auto* p5 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideRw32x16K64K4Kernel, err, /*fast_math=*/true);
            auto* p6 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideRw32x32K32K4Kernel, err, /*fast_math=*/true);
            auto* p7 = strata::poly::metal_detail::pipeline(
                kQ4kWideLibName, src, kQ4kWideRw64x16K64K4Kernel, err, /*fast_math=*/true);
            return p0 != nullptr && gpu::metal::max_threads(p0) >= 128u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 256u &&
                   p2 != nullptr && gpu::metal::max_threads(p2) >= 128u &&
                   p3 != nullptr && gpu::metal::max_threads(p3) >= 128u &&
                   p4 != nullptr && gpu::metal::max_threads(p4) >= 256u &&
                   p5 != nullptr && gpu::metal::max_threads(p5) >= 128u &&
                   p6 != nullptr && gpu::metal::max_threads(p6) >= 128u &&
                   p7 != nullptr && gpu::metal::max_threads(p7) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const std::string& dense_a10_q4k_m5u_source() {
    static const std::string src =
        std::string("#define POLY_Q4K_HOIST_M5U 1\n#define POLY_Q4K_HOIST_M5U_ONLY 1\n") +
        metal_detail::kDenseA10Q4kHoistMsl;
    return src;
}

// Lazily compiled and fetched ONLY when STRATA_METAL_MUSE_Q4K_M5U=1 (zero compile cost when Default-OFF).
MTL::ComputePipelineState* dense_a10_q4k_m5u_k8_pipe() noexcept {
    static MTL::ComputePipelineState* const p = []() -> MTL::ComputePipelineState* {
        try {
            std::string err;
            auto* pipe = strata::poly::metal_detail::pipeline(
                kQ4kHoistM5uLibName, dense_a10_q4k_m5u_source().c_str(), kQ4kHoistCoop16K8Kernel, err,
                /*fast_math=*/true);
            if (!pipe || gpu::metal::max_threads(pipe) < 256u) {
                return nullptr;
            }
            return pipe;
        } catch (...) {
            return nullptr;
        }
    }();
    return p;
}

MTL::ComputePipelineState* dense_a10_q4k_m5u_k64_k4_pipe() noexcept {
    static MTL::ComputePipelineState* const p = []() -> MTL::ComputePipelineState* {
        try {
            std::string err;
            auto* pipe = strata::poly::metal_detail::pipeline(
                kQ4kHoistM5uLibName, dense_a10_q4k_m5u_source().c_str(), kQ4kHoistCoop16K64K4Kernel, err,
                /*fast_math=*/true);
            if (!pipe || gpu::metal::max_threads(pipe) < 128u) {
                return nullptr;
            }
            return pipe;
        } catch (...) {
            return nullptr;
        }
    }();
    return p;
}

MTL::ComputePipelineState* dense_a10_q4k_m5u_k64_k8_pipe() noexcept {
    static MTL::ComputePipelineState* const p = []() -> MTL::ComputePipelineState* {
        try {
            std::string err;
            auto* pipe = strata::poly::metal_detail::pipeline(
                kQ4kHoistM5uLibName, dense_a10_q4k_m5u_source().c_str(), kQ4kHoistCoop16K64K8Kernel, err,
                /*fast_math=*/true);
            if (!pipe || gpu::metal::max_threads(pipe) < 256u) {
                return nullptr;
            }
            return pipe;
        } catch (...) {
            return nullptr;
        }
    }();
    return p;
}

bool dense_a10_q4k_hoist_ready() noexcept {
    static const bool ok = [] {
        g_q4k_hoist_ready_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const char* src = metal_detail::kDenseA10Q4kHoistMsl;
            auto* p0 = strata::poly::metal_detail::pipeline(
                kQ4kHoistLibName, src, kQ4kHoistCoop16Kernel, err, /*fast_math=*/true);
            auto* p1 = strata::poly::metal_detail::pipeline(
                kQ4kHoistLibName, src, kQ4kHoistTgsm16Kernel, err, /*fast_math=*/true);
            auto* p2 = strata::poly::metal_detail::pipeline(
                kQ4kHoistLibName, src, kQ4kHoistTgsm32Kernel, err, /*fast_math=*/true);
            auto* p3 = strata::poly::metal_detail::pipeline(
                kQ4kHoistLibName, src, kQ4kHoistGuSwigluKernel, err, /*fast_math=*/true);
            return p0 != nullptr && gpu::metal::max_threads(p0) >= 128u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p2 != nullptr && gpu::metal::max_threads(p2) >= 128u &&
                   p3 != nullptr && gpu::metal::max_threads(p3) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}


struct DenseA10Q4kHoistArgs {
    const void* x_h = nullptr;
    const void* w[8]{};
    void* y[8]{};
    uint64_t row_bytes = 0;
    uint32_t no[8]{};
    uint32_t tile_off[9]{};
    int32_t ni = 0;
    int32_t rows = 0;
    int32_t count = 1;
    float scale = 1.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(DenseA10Q4kHoistArgs) == 232);
static_assert(sizeof(DenseA10Q4kHoistArgs) <= 512);

struct DenseA10Q4kHoistGuArgs {
    const void* x_h = nullptr;
    const void* w_gate = nullptr;
    const void* w_up = nullptr;
    void* out_f16 = nullptr;
    void* out_f32 = nullptr;
    uint64_t row_bytes = 0;
    int32_t ni = 0;
    int32_t n_ff = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(DenseA10Q4kHoistGuArgs) == 64);

struct DenseA10Q4kN16DqArgs {
    const void* w_n16 = nullptr;
    void* dst_f16 = nullptr;
    int32_t ni = 0;
    int32_t n_slice = 0;
    int32_t tile_g0 = 0;
    int32_t pad = 0;
};
static_assert(sizeof(DenseA10Q4kN16DqArgs) == 32);

// Separate lazily-allocated 1 MiB FP16 activation scratch for wide-K Q4_K hoisted calls
// (e.g. ffn_down ni=19968, rows=16 -> 624 KiB > 256 KiB xh_main tile). Strictly 0 bytes when
// STRATA_METAL_MUSE_Q4K_MPP is off or on non-Apple10; leaves DenseA10Scratch accounting untouched.
struct DenseA10Q4kWideScratch {
    std::mutex mu;
    std::atomic<void*> xh_wide{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~DenseA10Q4kWideScratch() {
        void* p = xh_wide.load(std::memory_order_relaxed);
        if (p) {
            gpu::device_synchronize();
            gpu::free_device(p);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kQ4kWideXhBytes) != gpu::kSuccess || !p) {
            failed = true;
            return false;
        }
        xh_wide.store(p, std::memory_order_release);
        alloc_bytes.store(kQ4kWideXhBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

DenseA10Q4kWideScratch& dense_a10_q4k_wide_scratch() {
    static DenseA10Q4kWideScratch s;
    return s;
}

// Separate lazily-allocated capture-safe FP16 activation scratch for Wide-M Q4_K (rows in [17, 64]):
//   - xh_wide_main: 64 * 8192 * 2 B  = 1.0 MiB (n_embd <= 8192)
//   - xh_wide_ffn:  64 * 20480 * 2 B = 2.5 MiB (n_ff <= 20480, non-aliasing with xh_wide_main)
// Strictly 0 bytes when STRATA_METAL_MUSE_Q4K_WIDE is OFF or on non-Apple10.
struct DenseA10Q4kM64Scratch {
    std::mutex mu;
    std::atomic<void*> xh_wide_main{nullptr};
    std::atomic<void*> xh_wide_ffn{nullptr};
    std::vector<void*> retired;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~DenseA10Q4kM64Scratch() {
        void* p_main = xh_wide_main.load(std::memory_order_relaxed);
        void* p_ffn  = xh_wide_ffn.load(std::memory_order_relaxed);
        if (p_main || p_ffn || !retired.empty()) {
            gpu::device_synchronize();
            if (p_main) gpu::free_device(p_main);
            if (p_ffn)  gpu::free_device(p_ffn);
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p_main = nullptr;
        void* p_ffn = nullptr;
        const bool ok =
            gpu::malloc_device_raw(&p_main, kQ4kWideM64MainBytes) == gpu::kSuccess && p_main &&
            gpu::malloc_device_raw(&p_ffn, kQ4kWideM64FfnBytes) == gpu::kSuccess && p_ffn;
        if (!ok) {
            size_t extra = 0;
            if (p_main) { retired.push_back(p_main); extra += kQ4kWideM64MainBytes; }
            if (p_ffn)  { retired.push_back(p_ffn);  extra += kQ4kWideM64FfnBytes; }
            alloc_bytes.fetch_add(extra, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        xh_wide_main.store(p_main, std::memory_order_release);
        xh_wide_ffn.store(p_ffn, std::memory_order_release);
        alloc_bytes.fetch_add(kQ4kWideM64MainBytes + kQ4kWideM64FfnBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

DenseA10Q4kM64Scratch& dense_a10_q4k_m64_scratch() {
    static DenseA10Q4kM64Scratch s;
    return s;
}

// Separate lazily-allocated capture-safe 6.0 MiB FP16 activation scratch for Apple10 Pro 64G+
// TileQ4K_N16 multi-m_tile esg<4> suffix prefill (rows in [65, 384], ni <= 8192).
// Strictly 0 bytes on all non-Pro-64G+ tiers and when rows <= 64; never allocates inside capture.
struct DenseA10Q4kSuffixScratch {
    std::mutex mu;
    std::atomic<void*> xh_suffix_main{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~DenseA10Q4kSuffixScratch() {
        void* p = xh_suffix_main.load(std::memory_order_relaxed);
        if (p) {
            gpu::device_synchronize();
            gpu::free_device(p);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kQ4kSuffixMainBytes) != gpu::kSuccess || !p) {
            failed = true;
            return false;
        }
        xh_suffix_main.store(p, std::memory_order_release);
        alloc_bytes.store(kQ4kSuffixMainBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

DenseA10Q4kSuffixScratch& dense_a10_q4k_suffix_scratch() {
    static DenseA10Q4kSuffixScratch s;
    return s;
}


bool dispatch_q4k_wide_many(const void* const* ws, const void* x_h, float* const* ys,
                            const int* n_outs, int count, int ni, int rows,
                            float scale, int kernel_id, void* stream) {
    if (ws && count >= 1 && count <= 8) {
        for (int j = 0; j < count; ++j) {
            metal_planar_q4k_n16_guard("dispatch_q4k_wide_many", 12, ws[j]);
        }
    }
    if (!metal_dense_a10_q4k_wide_enabled()) return false;
    if (!ws || !x_h || !ys || !n_outs || count < 1 || count > 8) return false;
    if (rows < 17 || rows > 64 || ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi) return false;
    if (!std::isfinite(scale)) return false;

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    int64_t total_no_64 = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] <= 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        total_no_64 += int64_t(n_outs[j]);
    }
    if (total_no_64 <= 0 || total_no_64 > INT_MAX) return false;

    int pick = kernel_id;
    if (pick == 0) {
        if (!metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
            if (total_no_64 >= 65536) {
                pick = 4;  // tgsm_32x32_k4 (lm_head)
            } else if (rows >= 33) {
                pick = 7;  // rw_64x16_k64_k4
            } else if (total_no_64 <= 1024) {
                pick = 2;  // tgsm_32x16_k8 (small-N wkv)
            } else if (ni >= 16384 || total_no_64 >= 16384) {
                pick = 6;  // rw_32x32_k32_k4 (ffn_down, ffn_gate+up)
            } else {
                pick = 5;  // rw_32x16_k64_k4 (QKVG 8704, Q+Gate 8192, WO 6656)
            }
        } else {
            if (total_no_64 <= 1024) {
                pick = 2;  // tgsm_32x16_k8 (small-N wkv)
            } else if (total_no_64 >= 65536) {
                pick = (rows <= 24) ? 5 : ((rows >= 48) ? 7 : 4);  // lm_head
            } else if (rows <= 32) {
                pick = 5;  // rw_32x16_k64_k4 (1.18x-1.43x across qkvg, wo, ffn_gu, ffn_down)
            } else if (ni >= 16384 && rows <= 48) {
                pick = 5;  // rw_32x16_k64_k4 (ffn_down R=33..48)
            } else if (total_no_64 <= 6656 && ni <= 4096 && rows <= 48) {
                pick = 4;  // tgsm_32x32_k4 (wo R=33..48)
            } else {
                pick = 7;  // rw_64x16_k64_k4 (R=49..64 all shapes + qkvg/ffn_gu R=33..64)
            }
        }
    }

    const char* kname = kQ4kWideTgsm32x16K4Kernel;
    int tm = 32;
    int tn = 16;
    uint32_t kthreads = 128u;
    switch (pick) {
    case 1:
        kname = kQ4kWideTgsm32x16K4Kernel;
        tm = 32; tn = 16; kthreads = 128u;
        break;
    case 2:
        kname = kQ4kWideTgsm32x16K8Kernel;
        tm = 32; tn = 16; kthreads = 256u;
        break;
    case 3:
        kname = kQ4kWideTgsm64x16K4Kernel;
        tm = 64; tn = 16; kthreads = 128u;
        break;
    case 4:
        kname = kQ4kWideTgsm32x32K4Kernel;
        tm = 32; tn = 32; kthreads = 128u;
        break;
    case 5:
        kname = kQ4kWideRw32x16K64K4Kernel;
        tm = 32; tn = 16; kthreads = 128u;
        break;
    case 6:
        kname = kQ4kWideRw32x32K32K4Kernel;
        tm = 32; tn = 32; kthreads = 128u;
        break;
    case 7:
        kname = kQ4kWideRw64x16K64K4Kernel;
        tm = 64; tn = 16; kthreads = 128u;
        break;
    default:
        return false;
    }

    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(
        kQ4kWideLibName, metal_detail::kDenseA10Q4kWideMsl, kname, err, /*fast_math=*/true);
    if (!pipe || gpu::metal::max_threads(pipe) < kthreads) {
        return false;
    }

    DenseA10Q4kHoistArgs a{};
    a.x_h = x_h;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.rows = rows;
    a.count = count;
    a.scale = scale;
    a.tile_off[0] = 0u;

    const void* ptrs[17]{};
    gpu::metal::Access modes[17]{};
    size_t sizes[17]{};
    size_t nres = 0;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = x_bytes;

    uint64_t total_w_bytes = 0;
    uint64_t total_y_bytes = 0;
    for (int j = 0; j < count; ++j) {
        a.w[j] = ws[j];
        a.y[j] = static_cast<void*>(ys[j]);
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);

        const size_t w_b = size_t(row_bytes) * size_t(n_outs[j]);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        total_w_bytes += w_b;
    }
    const uint32_t total_tiles = a.tile_off[count];
    if (total_tiles == 0u) return false;

    for (int j = 0; j < count; ++j) {
        const size_t y_b = size_t(rows) * size_t(n_outs[j]) * 4ULL;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_y_bytes += y_b;
    }

    const uint32_t m_tiles = uint32_t((rows + tm - 1) / tm);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      total_w_bytes + x_bytes + total_y_bytes,
                                      2ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(total_no_64));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {total_tiles, 1u, m_tiles}, {kthreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, nres, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool dispatch_q4k_wide_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                     const float* x_f32, const void* xh_in,
                                     void* out_f16, int ni, int n_ff, int rows, void* stream) {
    metal_planar_q4k_n16_guard("dispatch_q4k_wide_gu_swiglu_f16", 12, w_gate);
    metal_planar_q4k_n16_guard("dispatch_q4k_wide_gu_swiglu_f16", 12, w_up);
    if (!metal_dense_a10_q4k_wide_enabled()) return false;
    if (!w_gate || !w_up || !out_f16) return false;
    if (!xh_in && !x_f32) return false;
    if (rows < 17 || rows > 64 || ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi || n_ff < 1) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(w_gate) | reinterpret_cast<uintptr_t>(w_up)) & 15ULL) != 0ULL) {
        return false;
    }
    const void* xh = xh_in ? xh_in : metal_dense_a10_to_half(x_f32, ni, rows, stream, /*use_sh_slot=*/false);
    if (!xh || xh == out_f16) return false;

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    DenseA10Q4kHoistGuArgs a{};
    a.x_h = xh;
    a.w_gate = w_gate;
    a.w_up = w_up;
    a.out_f16 = out_f16;
    a.out_f32 = nullptr;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.n_ff = n_ff;
    a.rows = rows;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    const size_t w_bytes = size_t(row_bytes) * size_t(n_ff);
    const size_t out_bytes = size_t(rows) * size_t(n_ff) * 2ULL;
    const void* ptrs[4] = {xh, w_gate, w_up, out_f16};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {x_bytes, w_bytes, w_bytes, out_bytes};

    constexpr uint32_t kThreads = 256u;  // 2 * K_HALF = 8 SGs
    const uint32_t grid_x = uint32_t((n_ff + 15) / 16);
    const uint32_t m_tiles = uint32_t((rows + 31) / 32);
    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(
        kQ4kWideLibName, metal_detail::kDenseA10Q4kWideMsl, kQ4kWideGuSwiglu32x16Kernel,
        err, /*fast_math=*/true);
    if (!pipe || gpu::metal::max_threads(pipe) < kThreads) {
        return false;
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      2ULL * w_bytes + x_bytes + out_bytes,
                                      4ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(n_ff));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {grid_x, 1u, m_tiles}, {kThreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, 4u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool q4k_n16_hw_ready() noexcept {
    if (!metal_detail::is_apple10() || !gpu::metal::optimize() ||
        metal_detail::metal_force_m3_enabled() || !metal_detail::mm_backend_is_m4()) {
        return false;
    }
    return metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

bool dense_a10_q4k_n16_esg4_pipelines_ready() noexcept {
    if (!q4k_n16_hw_ready()) return false;
    static const bool ok = [] {
        g_q4k_n16_esg4_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const char* src = metal_detail::kDenseA10Q4kN16Esg4Msl;
            static constexpr const char* kNames[] = {
                kQ4kN16Esg432x64K128Kernel,
                kQ4kN16Esg464x64K128Kernel,
                kQ4kN16GuEsg432x32K128Kernel,
                kQ4kN16GuEsg464x32K128Kernel,
            };
            for (const char* name : kNames) {
                auto* pipe = strata::poly::metal_detail::pipeline(
                    kQ4kN16Esg4LibName, src, name, err, /*fast_math=*/true);
                if (!pipe || gpu::metal::max_threads(pipe) < 128u) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool dispatch_q4k_n16_many(const void* const* ws_n16, const void* x_h, float* const* ys,
                           const int* n_outs, int count, int ni, int rows,
                           float scale, int kernel_id, void* stream) {
    if (!q4k_n16_hw_ready()) return false;
    if (!ws_n16 || !x_h || !ys || !n_outs || count < 1 || count > 8) return false;
    const bool is_esg4 = (kernel_id == 16 || kernel_id == 17);
    const int max_rows = is_esg4 ? 384 : 64;
    if (rows < 1 || rows > max_rows || ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi) return false;
    if (!std::isfinite(scale)) return false;
    if ((reinterpret_cast<uintptr_t>(x_h) & 7ULL) != 0ULL) return false;

    const char* kname = nullptr;
    const char* lib_name = kQ4kN16LibName;
    const char* msl_src = metal_detail::kDenseA10Q4kN16Msl;
    int tm = 16;
    int tn = 16;
    uint32_t kthreads = 128u;
    switch (kernel_id) {
    case 1:
        if (rows != 1) return false;
        kname = kQ4kN16M1K4Kernel;
        tm = 1; kthreads = 128u;
        break;
    case 2:
        if (rows != 1) return false;
        kname = kQ4kN16M1K8Kernel;
        tm = 1; kthreads = 256u;
        break;
    case 3:
        kname = kQ4kN16Rw16x16K64K4Kernel;
        tm = 16; kthreads = 128u;
        break;
    case 4:
        kname = kQ4kN16Rw16x16K64K8Kernel;
        tm = 16; kthreads = 256u;
        break;
    case 5:
        kname = kQ4kN16Rw32x16K64K4Kernel;
        tm = 32; kthreads = 128u;
        break;
    case 6:
        kname = kQ4kN16Rw32x16K64K8Kernel;
        tm = 32; kthreads = 256u;
        break;
    case 7:
        kname = kQ4kN16Rw64x16K64K4Kernel;
        tm = 64; kthreads = 128u;
        break;
    case 8:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw16x16K64K2Kernel;
        tm = 16; kthreads = 64u;
        break;
    case 9:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw16x16K64K4FastKernel;
        tm = 16; kthreads = 128u;
        break;
    case 10:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw16x16K64K6FastKernel;
        tm = 16; kthreads = 192u;
        break;
    case 11:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw16x16K64K8FastKernel;
        tm = 16; kthreads = 256u;
        break;
    case 12:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw32x16K64K2Kernel;
        tm = 32; kthreads = 64u;
        break;
    case 13:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw32x16K64K4FastKernel;
        tm = 32; kthreads = 128u;
        break;
    case 14:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw32x16K64K6FastKernel;
        tm = 32; kthreads = 192u;
        break;
    case 15:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Rw16x16K64K8MagicKernel;
        tm = 16; kthreads = 256u;
        break;
    case 16:
        if (!dense_a10_q4k_n16_esg4_pipelines_ready()) return false;
        lib_name = kQ4kN16Esg4LibName; msl_src = metal_detail::kDenseA10Q4kN16Esg4Msl;
        kname = kQ4kN16Esg432x64K128Kernel;
        tm = 32; tn = 64; kthreads = 128u;
        break;
    case 17:
        if (!dense_a10_q4k_n16_esg4_pipelines_ready()) return false;
        lib_name = kQ4kN16Esg4LibName; msl_src = metal_detail::kDenseA10Q4kN16Esg4Msl;
        kname = kQ4kN16Esg464x64K128Kernel;
        tm = 64; tn = 64; kthreads = 128u;
        break;
    default:
        return false;
    }

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    int64_t total_no_64 = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws_n16[j] || !ys[j] || n_outs[j] < tn || (n_outs[j] % tn) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws_n16[j]) & 15ULL) != 0ULL) return false;
        total_no_64 += int64_t(n_outs[j]);
    }
    if (total_no_64 <= 0 || total_no_64 > INT_MAX) return false;

    std::string err;
    MTL::ComputePipelineState* pipe = nullptr;
    try {
        pipe = strata::poly::metal_detail::pipeline(
            lib_name, msl_src, kname, err, /*fast_math=*/true);
    } catch (...) {
        return false;
    }
    if (!pipe || gpu::metal::max_threads(pipe) < kthreads) {
        return false;
    }

    DenseA10Q4kHoistArgs a{};
    a.x_h = x_h;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.rows = rows;
    a.count = count;
    a.scale = scale;
    a.tile_off[0] = 0u;

    const void* ptrs[17]{};
    gpu::metal::Access modes[17]{};
    size_t sizes[17]{};
    size_t nres = 0;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = x_bytes;

    uint64_t total_w_bytes = 0;
    uint64_t total_y_bytes = 0;
    for (int j = 0; j < count; ++j) {
        a.w[j] = ws_n16[j];
        a.y[j] = static_cast<void*>(ys[j]);
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t(n_outs[j] / tn);

        const size_t w_b = size_t(row_bytes) * size_t(n_outs[j]);
        ptrs[nres] = ws_n16[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        total_w_bytes += w_b;
    }
    const uint32_t total_tiles = a.tile_off[count];
    if (total_tiles == 0u) return false;

    for (int j = 0; j < count; ++j) {
        const size_t y_b = size_t(rows) * size_t(n_outs[j]) * 4ULL;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_y_bytes += y_b;
    }

    const uint32_t m_tiles = (kernel_id <= 2) ? 1u : uint32_t((rows + tm - 1) / tm);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      total_w_bytes + x_bytes + total_y_bytes,
                                      2ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(total_no_64));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {total_tiles, 1u, m_tiles}, {kthreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, nres, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool dispatch_q4k_n16_gu_swiglu_f16(const void* w_gate_n16, const void* w_up_n16,
                                    const void* x_h, void* out_f16,
                                    int ni, int n_ff, int rows, int kernel_id, void* stream) {
    if (!q4k_n16_hw_ready()) return false;
    if (!w_gate_n16 || !w_up_n16 || !x_h || !out_f16 || x_h == out_f16) return false;
    const bool is_esg4 = (kernel_id == 8 || kernel_id == 9);
    const int max_rows = is_esg4 ? 384 : 64;
    const int tn_eff = is_esg4 ? 32 : 16;
    if (rows < 1 || rows > max_rows || ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi) return false;
    if (n_ff < tn_eff || (n_ff % tn_eff) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_gate_n16) | reinterpret_cast<uintptr_t>(w_up_n16)) & 15ULL) != 0ULL) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_h) & 7ULL) != 0ULL) return false;
    if (is_esg4 && (reinterpret_cast<uintptr_t>(out_f16) & 15ULL) != 0ULL) return false;

    const char* kname = nullptr;
    const char* lib_name = kQ4kN16LibName;
    const char* msl_src = metal_detail::kDenseA10Q4kN16Msl;
    int tm = 16;
    uint32_t kthreads = 256u;  // 2 * K_HALF = 8 SGs
    switch (kernel_id) {
    case 1:
        if (rows != 1) return false;
        kname = kQ4kN16GuSwigluM1Kernel;
        tm = 1; kthreads = 256u;
        break;
    case 2:
        kname = kQ4kN16GuSwiglu16x16Kernel;
        tm = 16; kthreads = 256u;
        break;
    case 3:
        kname = kQ4kN16GuSwiglu32x16Kernel;
        tm = 32; kthreads = 256u;
        break;
    case 4:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Gu16x16K64Kh2Kernel;
        tm = 16; kthreads = 128u;
        break;
    case 5:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Gu32x16K64Kh3Kernel;
        tm = 32; kthreads = 192u;
        break;
    case 6:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Gu16x16K64Kh4FastKernel;
        tm = 16; kthreads = 256u;
        break;
    case 7:
        if (!dense_a10_q4k_n16_w4_pipelines_ready()) return false;
        lib_name = kQ4kN16W4LibName; msl_src = metal_detail::kDenseA10Q4kN16W4Msl;
        kname = kQ4kN16Gu32x16K64Kh2Kernel;
        tm = 32; kthreads = 128u;
        break;
    case 8:
        if (!dense_a10_q4k_n16_esg4_pipelines_ready()) return false;
        lib_name = kQ4kN16Esg4LibName; msl_src = metal_detail::kDenseA10Q4kN16Esg4Msl;
        kname = kQ4kN16GuEsg432x32K128Kernel;
        tm = 32; kthreads = 128u;
        break;
    case 9:
        if (!dense_a10_q4k_n16_esg4_pipelines_ready()) return false;
        lib_name = kQ4kN16Esg4LibName; msl_src = metal_detail::kDenseA10Q4kN16Esg4Msl;
        kname = kQ4kN16GuEsg464x32K128Kernel;
        tm = 64; kthreads = 128u;
        break;
    default:
        return false;
    }

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    std::string err;
    MTL::ComputePipelineState* pipe = nullptr;
    try {
        pipe = strata::poly::metal_detail::pipeline(
            lib_name, msl_src, kname, err, /*fast_math=*/true);
    } catch (...) {
        return false;
    }
    if (!pipe || gpu::metal::max_threads(pipe) < kthreads) {
        return false;
    }

    DenseA10Q4kHoistGuArgs a{};
    a.x_h = x_h;
    a.w_gate = w_gate_n16;
    a.w_up = w_up_n16;
    a.out_f16 = out_f16;
    a.out_f32 = nullptr;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.n_ff = n_ff;
    a.rows = rows;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    const size_t w_bytes = size_t(row_bytes) * size_t(n_ff);
    const size_t out_bytes = size_t(rows) * size_t(n_ff) * 2ULL;
    const void* ptrs[4] = {x_h, w_gate_n16, w_up_n16, out_f16};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {x_bytes, w_bytes, w_bytes, out_bytes};

    const uint32_t grid_x = uint32_t(n_ff / tn_eff);
    const uint32_t m_tiles = (kernel_id == 1) ? 1u : uint32_t((rows + tm - 1) / tm);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      2ULL * w_bytes + x_bytes + out_bytes,
                                      4ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(n_ff));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {grid_x, 1u, m_tiles}, {kthreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, 4u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool dispatch_q4k_n16_dq_to_f16(const void* w_n16, void* dst_f16,
                                int ni, int n0, int n_slice, void* stream) {
    if (!q4k_n16_hw_ready()) return false;
    if (!w_n16 || !dst_f16 || w_n16 == dst_f16) return false;
    if (ni < 256 || (ni % 256) != 0 || n0 < 0 || (n0 % 16) != 0 || n_slice < 1) return false;
    if (((reinterpret_cast<uintptr_t>(w_n16) | reinterpret_cast<uintptr_t>(dst_f16)) & 15ULL) != 0ULL) {
        return false;
    }

    constexpr uint32_t kThreads = 128u;  // 4 SGs/TG
    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(
        kQ4kN16LibName, metal_detail::kDenseA10Q4kN16Msl, kQ4kN16DqToF16Kernel, err, /*fast_math=*/true);
    if (!pipe || gpu::metal::max_threads(pipe) < kThreads) {
        return false;
    }

    DenseA10Q4kN16DqArgs a{};
    a.w_n16 = w_n16;
    a.dst_f16 = dst_f16;
    a.ni = ni;
    a.n_slice = n_slice;
    a.tile_g0 = n0 / 16;

    const uint64_t n_sb = uint64_t(ni / 256);
    const uint64_t n_stripes = uint64_t((n_slice + 15) / 16);
    const uint64_t total_tiles = n_stripes * n_sb;
    const uint32_t grid_x = uint32_t((total_tiles + 3ULL) / 4ULL);

    const size_t w_span_bytes = size_t(uint64_t(a.tile_g0) + n_stripes) * 16ULL * size_t(n_sb) * 144ULL;
    const size_t w_read_bytes = size_t(n_slice) * size_t(n_sb) * 144ULL;
    const size_t dst_bytes = size_t(n_slice) * size_t(ni) * 2ULL;
    const void* ptrs[2] = {w_n16, dst_f16};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {w_span_bytes, dst_bytes};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Quantize,
                                      uint64_t(w_read_bytes) + uint64_t(dst_bytes), 0ULL);
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {grid_x, 1u, 1u}, {kThreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, 2u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool dispatch_q4k_hoist_many(const void* const* ws, const void* x_h, float* const* ys,
                             const int* n_outs, int count, int ni, int rows,
                             float scale, void* stream, int force_k64_sg = 0) {
    if (ws && count >= 1 && count <= 8) {
        for (int j = 0; j < count; ++j) {
            metal_planar_q4k_n16_guard("dispatch_q4k_hoist_many", 12, ws[j]);
        }
    }
    if (force_k64_sg == 0 && rows > 16 && rows <= 64 && metal_dense_a10_q4k_wide_enabled()) {
        return dispatch_q4k_wide_many(ws, x_h, ys, n_outs, count, ni, rows, scale, /*kernel_id=*/0, stream);
    }
    if (!metal_dense_a10_q4k_hoist_enabled()) return false;
    if (!ws || !x_h || !ys || !n_outs || count < 1 || count > 8) return false;
    if (rows < 2 || rows > 16 || ni < 256 || (ni % 256) != 0) return false;
    if (!std::isfinite(scale)) return false;

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    int64_t total_no_64 = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] <= 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        total_no_64 += int64_t(n_outs[j]);
    }
    if (total_no_64 <= 0 || total_no_64 > INT_MAX) return false;

    // Hardware-validated Apple10 dispatch heuristic (Pro & 64c Ultra):
    //   - Large-N (no >= 65536, rows >= 9, e.g. lm_head M=9..16):   poly_a10_q4k_hoist_tgsm_32_k4
    //   - Non-Ultra M5 Pro with STRATA_METAL_MUSE_Q4K_M5U=1:
    //       * wkv / ffn_down / wo -> poly_a10_q4k_hoist_coop_16_k64_k8 (256 thr, TK=64 direct rw)
    //       * QKVG / Q+Gate (6656 < total_no < 65536) -> poly_a10_q4k_hoist_coop_16_k64_k4 (128 thr, TK=64)
    //   - M5 Ultra (64c) with STRATA_METAL_MUSE_Q4K_M5U=1:
    //       * Small-N (total_no <= 1024, n_sb >= 8) -> poly_a10_q4k_hoist_coop_16_k8 (256 thr)
    //       * Wide-K (ni >= 16384, n_sb >= 16) / QKVG (6656 < total_no < 65536, n_sb >= 16) -> coop_16_k64_k4 (128 thr)
    const int n_sb = ni >> 8;
    const char* kname = kQ4kHoistCoop16Kernel;
    int tn = 16;
    uint32_t kthreads = 128u;  // K_SG = 4
    MTL::ComputePipelineState* pipe = nullptr;
    if (force_k64_sg == 4 || force_k64_sg == 8) {
        pipe = (force_k64_sg == 8) ? dense_a10_q4k_m5u_k64_k8_pipe() : dense_a10_q4k_m5u_k64_k4_pipe();
        if (!pipe) return false;
        kname = (force_k64_sg == 8) ? kQ4kHoistCoop16K64K8Kernel : kQ4kHoistCoop16K64K4Kernel;
        tn = 16;
        kthreads = (force_k64_sg == 8) ? 256u : 128u;
    } else if (dense_a10_q4k_m5u_flag_on_impl()) {
        const bool is_ultra = metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo());
        if (!(total_no_64 >= 65536 && rows >= 9)) {
            if (is_ultra) {
                const bool want_k8 = (total_no_64 <= 1024 && n_sb >= 8);
                const bool want_k64_k4 =
                    !want_k8 &&
                    ((ni >= 16384 && n_sb >= 16) ||
                     (total_no_64 > 6656 && total_no_64 < 65536 && n_sb >= 16));
                if (want_k8) {
                    if (auto* k8_pipe = dense_a10_q4k_m5u_k8_pipe()) {
                        pipe = k8_pipe;
                        kname = kQ4kHoistCoop16K8Kernel;
                        tn = 16;
                        kthreads = 256u;  // K_SG = 8
                    }
                } else if (want_k64_k4) {
                    if (auto* p = dense_a10_q4k_m5u_k64_k4_pipe()) {
                        pipe = p;
                        kname = kQ4kHoistCoop16K64K4Kernel;
                        tn = 16;
                        kthreads = 128u;  // K_SG = 4
                    }
                }
            } else {
                const bool want_k64_k8 =
                    (total_no_64 <= 1024 && n_sb >= 8) ||
                    (ni >= 16384 && n_sb >= 16) ||
                    (total_no_64 >= 4096 && total_no_64 <= 6656 && n_sb >= 16);
                const bool want_k64_k4 =
                    !want_k64_k8 && (total_no_64 > 6656 && total_no_64 < 65536 && n_sb >= 16);
                if (want_k64_k8) {
                    if (auto* p = dense_a10_q4k_m5u_k64_k8_pipe()) {
                        pipe = p;
                        kname = kQ4kHoistCoop16K64K8Kernel;
                        tn = 16;
                        kthreads = 256u;  // K_SG = 8
                    }
                } else if (want_k64_k4) {
                    if (auto* p = dense_a10_q4k_m5u_k64_k4_pipe()) {
                        pipe = p;
                        kname = kQ4kHoistCoop16K64K4Kernel;
                        tn = 16;
                        kthreads = 128u;  // K_SG = 4
                    }
                }
            }
        }
    }
    if (!pipe) {
        if (total_no_64 >= 65536 && rows >= 9) {
            kname = kQ4kHoistTgsm32Kernel;
            tn = 32;
        } else if (ni >= 12288 && rows <= 12) {
            kname = kQ4kHoistTgsm16Kernel;
            tn = 16;
        }
        std::string err;
        pipe = strata::poly::metal_detail::pipeline(
            kQ4kHoistLibName, metal_detail::kDenseA10Q4kHoistMsl, kname, err, /*fast_math=*/true);
        if (!pipe || gpu::metal::max_threads(pipe) < kthreads) {
            return false;
        }
    }

    DenseA10Q4kHoistArgs a{};
    a.x_h = x_h;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.rows = rows;
    a.count = count;
    a.scale = scale;
    a.tile_off[0] = 0u;

    const void* ptrs[17]{};
    gpu::metal::Access modes[17]{};
    size_t sizes[17]{};
    size_t nres = 0;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = x_bytes;

    uint64_t total_w_bytes = 0;
    uint64_t total_y_bytes = 0;
    for (int j = 0; j < count; ++j) {
        a.w[j] = ws[j];
        a.y[j] = static_cast<void*>(ys[j]);
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);

        const size_t w_b = size_t(row_bytes) * size_t(n_outs[j]);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        total_w_bytes += w_b;
    }
    const uint32_t total_tiles = a.tile_off[count];
    if (total_tiles == 0u) return false;

    for (int j = 0; j < count; ++j) {
        const size_t y_b = size_t(rows) * size_t(n_outs[j]) * 4ULL;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_y_bytes += y_b;
    }

    const uint32_t m_tiles = uint32_t((rows + 15) / 16);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      total_w_bytes + x_bytes + total_y_bytes,
                                      2ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(total_no_64));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {total_tiles, 1u, m_tiles}, {kthreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, nres, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}


}  // namespace

namespace metal_detail {

bool dense_a10_q4k_hoist_flag_on() noexcept {
    return dense_a10_q4k_hoist_flag_on_impl();
}

bool dense_a10_q4k_m5u_flag_on() noexcept {
    return dense_a10_q4k_m5u_flag_on_impl();
}

bool dense_a10_q4k_hoist_ready_probed() noexcept {
    return g_q4k_hoist_ready_probed.load(std::memory_order_acquire);
}

size_t dense_a10_q4k_wide_scratch_allocated_bytes() noexcept {
    return dense_a10_q4k_wide_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool dense_a10_q4k_wide_flag_on() noexcept {
    return dense_a10_q4k_wide_flag_on_impl();
}

size_t dense_a10_q4k_wide_m64_scratch_allocated_bytes() noexcept {
    return dense_a10_q4k_m64_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool dense_a10_q4k_wide_pipelines_probed() noexcept {
    return g_q4k_wide_pipelines_probed.load(std::memory_order_acquire);
}

bool dense_a10_q4k_wide_mul_many_f16_explicit(const void* const* ws, const void* x_h, float* const* ys,
                                              const int* n_outs, int count, int ni, int rows,
                                              float scale, int kernel_id, void* stream) {
    return dispatch_q4k_wide_many(ws, x_h, ys, n_outs, count, ni, rows, scale, kernel_id, stream);
}

bool dense_a10_q4k_hoist_k64_mul_many_f16_explicit(const void* const* ws, const void* x_h, float* const* ys,
                                                   const int* n_outs, int count, int ni, int rows,
                                                   float scale, int k_sg, void* stream) {
    if (k_sg != 4 && k_sg != 8) return false;
    return dispatch_q4k_hoist_many(ws, x_h, ys, n_outs, count, ni, rows, scale, stream, /*force_k64_sg=*/k_sg);
}

bool dense_a10_q4k_wide_gu_swiglu_f16_explicit(const void* w_gate, const void* w_up,
                                               const void* x_h, void* out_f16,
                                               int ni, int n_ff, int rows, void* stream) {
    return dispatch_q4k_wide_gu_swiglu_f16(w_gate, w_up, /*x_f32=*/nullptr, x_h, out_f16, ni, n_ff, rows, stream);
}

bool dense_a10_q4k_n16_w4_pipelines_probed() noexcept {
    return g_q4k_n16_w4_pipelines_probed.load(std::memory_order_acquire);
}

bool dense_a10_q4k_n16_esg4_pipelines_probed() noexcept {
    return g_q4k_n16_esg4_pipelines_probed.load(std::memory_order_acquire);
}

size_t dense_a10_q4k_suffix_scratch_allocated_bytes() noexcept {
    return dense_a10_q4k_suffix_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

int dense_a10_q4k_n16_pick_mul_many_kid(const MetalHwTopo& topo, bool w4_enabled,
                                        int count, int n_in, int64_t total_no, int rows,
                                        int* out_base_kid,
                                        bool all_no_aligned_64,
                                        bool autotune) noexcept {
    const bool is_ultra = is_apple10_ultra_96g_tier(topo);
    const bool is_pro = is_apple10_pro_64g_tier(topo) && !is_ultra;
    const bool esg4_eligible =
        is_pro && w4_enabled && autotune &&
        total_no >= 64 && total_no < 65536 && all_no_aligned_64 && (total_no % 64) == 0;

    if (rows < 1 || rows > 384) {
        if (out_base_kid) *out_base_kid = 0;
        return 0;
    }
    if (rows > 64) {
        if (out_base_kid) *out_base_kid = 0;
        if (!esg4_eligible) return 0;
        return (rows <= 96) ? 16 : 17;  // esg4_32x64_k128 (65..96), esg4_64x64_k128 (97..384)
    }

    // Hardware-calibrated Apple10 TileQ4K_N16 baseline variant table:
    //   1=m1_k4, 2=m1_k8, 3=rw_16x16_k64_k4, 4=rw_16x16_k64_k8,
    //   5=rw_32x16_k64_k4, 6=rw_32x16_k64_k8, 7=rw_64x16_k64_k4
    int base_kid = 0;
    if (rows == 1) {
        // Measured on Pro 20c & Ultra 64c: m1_k4 beats raw native_mmvq on 202K lm_head (1.02x / 1.03x)
        // and on 64c Ultra ffn_down (n_in >= 16384: 819.6 vs 779.6 GB/s), while m1_k8 stays optimal elsewhere.
        base_kid = (total_no >= 65536 || (n_in >= 16384 && is_ultra)) ? 1 : 2;
    } else if (rows <= 12) {
        // On 64c Ultra 202K lm_head, rw_16x16_k4 reaches 939/927 vs 855/842 GB/s for rw_16x16_k8.
        base_kid = (total_no >= 65536 && is_ultra) ? 3 : 4;
    } else if (rows <= 16) {
        base_kid = (total_no >= 4096 && n_in <= 8192) ? 3 : 4;  // kRw16x16K4 vs kRw16x16K8
    } else if (rows <= 32) {
        base_kid = (total_no <= 1024) ? 6 : 5;  // kRw32x16K8 vs kRw32x16K4
    } else {
        base_kid = (total_no < 2048) ? 5 : 7;  // kRw32x16K4 vs kRw64x16K4
    }
    if (out_base_kid) *out_base_kid = base_kid;

    int kernel_id = base_kid;
    if (rows >= 2 && w4_enabled) {
        if (is_ultra) {
            if (rows <= 32) {
                // Wave 4 validated Apple10 Ultra fast-path table (8..14), byte-identical to cb15eb418;
                // fails closed to base_kid on compile error (Proposal 2 routing is Apple10 Pro only).
                if (rows <= 12) {
                    if (total_no >= 65536) {
                        kernel_id = 10;  // rw_16x16_k64_k6_fast (lm_head R=8)
                    } else if (n_in >= 16384) {
                        kernel_id = 11;  // rw_16x16_k64_k8_fast (ffn_down R=8..12)
                    } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                        kernel_id = 9;   // rw_16x16_k64_k4_fast (wo R=8..12)
                    }
                } else if (rows <= 16) {
                    if (total_no >= 65536) {
                        kernel_id = 8;   // rw_16x16_k64_k2 (lm_head R=16)
                    } else if (n_in >= 16384) {
                        kernel_id = 10;  // rw_16x16_k64_k6_fast (ffn_down R=16)
                    } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                        kernel_id = 9;   // rw_16x16_k64_k4_fast (wo R=16)
                    }
                } else {
                    if (total_no >= 65536) {
                        kernel_id = 12;  // rw_32x16_k64_k2 (lm_head R=24,32)
                    } else if (total_no <= 1024) {
                        kernel_id = 6;   // unchanged baseline rw_32x16_k64_k8
                    } else if (count == 1 && n_in <= 4096 && rows <= 24) {
                        kernel_id = 14;  // rw_32x16_k64_k6_fast (wo R=24)
                    } else {
                        kernel_id = 13;  // rw_32x16_k64_k4_fast (qkvg/wo/ffn_down R=24,32)
                    }
                }
            }
        } else if (is_pro && rows <= 64) {
            // Hardware-validated Apple10 Pro (apple10-64g+) fast-path table (8..15, 17 @ R=64); fails closed to base_kid.
            if (rows == 64 && esg4_eligible) {
                kernel_id = 17;  // esg4_64x64_k128 (Gate 0: 172.73 ms vs 185.01 ms B0_prod_n16, 1.071x)
            } else if (rows <= 16) {
                if (total_no >= 65536) {
                    kernel_id = 9;   // rw_16x16_k64_k4_fast (lm_head)
                } else if (n_in >= 16384) {
                    kernel_id = 10;  // rw_16x16_k64_k6_fast (ffn_down)
                } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                    kernel_id = 15;  // rw_16x16_k64_k8_magic (wo R=2..16; beats k8_fast U8 at R=8,12,16)
                } else if (total_no >= 4096 && n_in <= 8192) {
                    kernel_id = 10;  // rw_16x16_k64_k6_fast (qkvg R=2..16; eliminates R<=12 non-W4 fallthrough)
                }
            } else if (rows <= 32) {
                if (total_no >= 65536) {
                    kernel_id = 12;  // rw_32x16_k64_k2 (lm_head)
                } else if (total_no <= 1024) {
                    kernel_id = 6;   // unchanged baseline rw_32x16_k64_k8
                } else {
                    kernel_id = 13;  // rw_32x16_k64_k4_fast (qkvg/wo/ffn_down R=17..32; cold-pool +2.78 ms/st @ R=32, +0.37 ms/st @ R=24)
                }
            } else {
                // rows in 33..63 (plus R=64 lm_head or non-64-aligned fallback):
                if (total_no >= 65536) {
                    kernel_id = 12;  // rw_32x16_k64_k2 (lm_head R=33..64)
                } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                    kernel_id = 12;  // rw_32x16_k64_k2 (wo R=33..63)
                } else if (rows <= 48 && total_no >= 4096 && n_in <= 8192) {
                    kernel_id = 12;  // rw_32x16_k64_k2 (qkvg R=33..48)
                }
            }
        } else if (is_apple10_gen17(topo) && rows <= 64) {
            // Unmeasured Apple10 tiers (explicit STRATA_METAL_MUSE_Q4K_W4=1 opt-in only):
            // byte-identical to pre-Proposal-2 Wave 5A table (zero Proposal 2 leakage).
            if (rows <= 12) {
                if (total_no >= 65536) {
                    kernel_id = 9;
                } else if (n_in >= 16384) {
                    kernel_id = 10;
                } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                    kernel_id = 11;
                }
            } else if (rows <= 16) {
                if (total_no >= 65536) {
                    kernel_id = 9;
                } else if (n_in >= 16384) {
                    kernel_id = 10;
                } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                    kernel_id = 11;
                } else if (total_no >= 4096 && n_in <= 8192) {
                    kernel_id = 10;
                }
            } else if (rows <= 32) {
                if (total_no >= 65536) {
                    kernel_id = 12;
                } else if (total_no <= 1024) {
                    kernel_id = 6;
                } else if (rows <= 24) {
                    kernel_id = 14;
                } else {
                    kernel_id = 13;
                }
            } else {
                if (total_no >= 65536) {
                    kernel_id = 12;
                } else if (count == 1 && n_in <= 4096 && total_no >= 4096) {
                    kernel_id = 12;
                } else if (rows <= 48 && total_no >= 4096 && n_in <= 8192) {
                    kernel_id = 12;
                }
            }
        }
    }
    return kernel_id;
}

int dense_a10_q4k_n16_pick_gu_swiglu_kid(const MetalHwTopo& topo, bool w4_enabled,
                                         int n_in, int n_ff, int rows,
                                         int* out_base_kid,
                                         bool autotune) noexcept {
    (void) n_in;
    const bool is_ultra = is_apple10_ultra_96g_tier(topo);
    const bool is_pro = is_apple10_pro_64g_tier(topo) && !is_ultra;
    const bool esg4_eligible =
        is_pro && w4_enabled && autotune && n_ff >= 32 && (n_ff % 32) == 0 && n_ff < 65536;

    if (rows < 1 || rows > 384) {
        if (out_base_kid) *out_base_kid = 0;
        return 0;
    }
    if (rows > 64) {
        if (out_base_kid) *out_base_kid = 0;
        if (!esg4_eligible) return 0;
        return (rows <= 96) ? 8 : 9;  // gu_esg4_32x32_k128 (65..96), gu_esg4_64x32_k128 (97..384)
    }

    const int base_kid = (rows == 1) ? 1 : ((rows <= 16) ? 2 : 3);
    if (out_base_kid) *out_base_kid = base_kid;

    int kernel_id = base_kid;
    if (rows >= 2 && rows <= 64 && w4_enabled) {
        if (is_ultra) {
            // Apple10 Ultra (apple10-ultra-96g+): keep R<=32 byte-identical (R=13..16 -> 4, R=17..32 -> 5);
            // route R=33..64 to gu_32x16_k64_kh2 (kid=7).
            if (rows >= 13 && rows <= 32) {
                kernel_id = (rows <= 16) ? 4 : 5;  // gu_16x16_k64_kh2 (R=13..16), gu_32x16_k64_kh3 (R=17..32)
            } else if (rows >= 33) {
                kernel_id = 7;  // gu_32x16_k64_kh2 (R=33..64)
            }
        } else if (is_pro) {
            if (rows == 64 && esg4_eligible) {
                kernel_id = 9;  // gu_esg4_64x32_k128 (Gate 0: 172.73 ms vs 185.01 ms B0_prod_n16, 1.071x)
            } else if (rows <= 10) {
                kernel_id = 6;  // gu_16x16_k64_kh4_fast (Gate 0: -0.929 ms @ R=8)
            } else if (rows <= 16) {
                kernel_id = 4;  // gu_16x16_k64_kh2 (Gate 0: -1.068 ms @ R=12, optimal @ R=16)
            } else if (rows <= 26) {
                kernel_id = 5;  // gu_32x16_k64_kh3 (Gate 0: V_oracle optimal @ R=24)
            } else {
                kernel_id = 7;  // gu_32x16_k64_kh2 (Gate 0: -0.399 ms / -1.694 ms 52L @ R=32, -1.374 ms @ R=48)
            }
        } else if (is_apple10_gen17(topo) && rows >= 13) {
            // Unmeasured Apple10 tiers (explicit STRATA_METAL_MUSE_Q4K_W4=1 opt-in only): byte-identical to cb15eb418.
            kernel_id = (rows <= 16) ? 4 : 5;
        }
    }
    return kernel_id;
}

bool dense_a10_q4k_n16_mul_many_f16_explicit(const void* const* ws_n16, const void* x_h, float* const* ys,
                                             const int* n_outs, int count, int ni, int rows,
                                             float scale, int kernel_id, void* stream) {
    return dispatch_q4k_n16_many(ws_n16, x_h, ys, n_outs, count, ni, rows, scale, kernel_id, stream);
}

bool dense_a10_q4k_n16_gu_swiglu_f16_explicit(const void* w_gate_n16, const void* w_up_n16,
                                              const void* x_h, void* out_f16,
                                              int ni, int n_ff, int rows, int kernel_id, void* stream) {
    return dispatch_q4k_n16_gu_swiglu_f16(w_gate_n16, w_up_n16, x_h, out_f16, ni, n_ff, rows, kernel_id, stream);
}

bool dense_a10_q4k_n16_dq_to_f16_explicit(const void* w_n16, void* dst_f16,
                                          int ni, int n0, int n_slice, void* stream) {
    return dispatch_q4k_n16_dq_to_f16(w_n16, dst_f16, ni, n0, n_slice, stream);
}


void warm_dense_a10_muse_q4k_pipelines() {
    if (dense_a10_q4k_hoist_flag_on_impl()) {
        if (dense_a10_q4k_hoist_ready()) {
            (void) dense_a10_q4k_wide_scratch().ensure(nullptr);
            if (dense_a10_q4k_m5u_flag_on_impl()) {
                if (metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                    (void) dense_a10_q4k_m5u_k8_pipe();
                    (void) dense_a10_q4k_m5u_k64_k4_pipe();
                } else {
                    (void) dense_a10_q4k_m5u_k64_k4_pipe();
                    (void) dense_a10_q4k_m5u_k64_k8_pipe();
                }
            }
            if (dense_a10_q4k_wide_flag_on_impl() &&
                metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp) {
                if (dense_a10_q4k_wide_ready()) {
                    (void) dense_a10_q4k_m64_scratch().ensure(nullptr);
                }
            }
        }
    }
    if (metal_planar_q4k_n16_registry_active() && metal_muse_planar_q4k_n16_enabled() &&
        metal_dense_a10_q4k_n16_pipelines_ready()) {
        (void) dense_a10_q4k_wide_scratch().ensure(nullptr);
        (void) dense_a10_q4k_m64_scratch().ensure(nullptr);
        if (muse_q4k_w4_flag_on_impl() && dense_a10_q4k_n16_w4_pipelines_ready()) {
            if (metal_dense_a10_q4k_n16_max_rows(
                    metal_detail::hw_topo(),
                    metal_detail::metal_autotune_enabled(),
                    metal_detail::metal_force_m3_enabled()) > 64) {
                (void) dense_a10_q4k_n16_esg4_pipelines_ready();
            }
        }
    }
}

int dense_a10_muse_q4k_fits(int ni, int no, int rows) noexcept {
    if (!metal_dense_a10_q4k_hoist_enabled()) return -1;
    const int q4k_max_r = metal_dense_a10_q4k_wide_enabled() ? 64 : 16;
    if (rows < 2 || rows > q4k_max_r) return -1;
    return (ni >= 256 && (ni % 256) == 0 && ni <= kQ4kHoistMaxNi && no >= 1) ? 1 : 0;
}

int dense_a10_muse_q4k_many_fits(int ni, const int* n_outs, int count, int rows) noexcept {
    if (!n_outs || count < 1 || count > 8 || !metal_dense_a10_q4k_hoist_enabled()) return -1;
    const int q4k_max_r = metal_dense_a10_q4k_wide_enabled() ? 64 : 16;
    if (rows < 2 || rows > q4k_max_r) return -1;
    if (ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi) return 0;
    int64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (n_outs[j] <= 0) return 0;
        sum_no += n_outs[j];
    }
    return (sum_no > 0 && sum_no <= INT_MAX) ? 1 : 0;
}

void* dense_a10_muse_q4k_m64_xh_buf(int ni, int rows, bool use_sh_slot, void* stream, bool& handled) {
    handled = false;
    if (rows > 64 && rows <= 384 && !use_sh_slot && metal_dense_a10_q4k_n16_max_rows_now() > 64) {
        const size_t need = size_t(rows) * size_t(ni) * 2ULL;
        if (need <= kQ4kSuffixMainBytes) {
            handled = true;
            auto& suf = dense_a10_q4k_suffix_scratch();
            if (!suf.ensure(stream)) return nullptr;
            return suf.xh_suffix_main.load(std::memory_order_acquire);
        }
    }
    const bool q4k_n16_active =
        metal_planar_q4k_n16_registry_active() && metal_muse_planar_q4k_n16_enabled();
    if (rows > 16 && rows <= 64 && (metal_dense_a10_q4k_wide_enabled() || q4k_n16_active)) {
        const size_t need = size_t(rows) * size_t(ni) * 2ULL;
        const size_t cap = use_sh_slot ? kQ4kWideM64FfnBytes : kQ4kWideM64MainBytes;
        if (need <= cap) {
            handled = true;
            auto& wide64 = dense_a10_q4k_m64_scratch();
            if (!wide64.ensure(stream)) return nullptr;
            return use_sh_slot ? wide64.xh_wide_ffn.load(std::memory_order_acquire)
                               : wide64.xh_wide_main.load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

void* dense_a10_muse_q4k_wide_xh_buf(int ni, int rows, bool use_sh_slot, void* stream) {
    const size_t need = size_t(rows) * size_t(ni) * 2ULL;
    const bool q4k_n16_active =
        metal_planar_q4k_n16_registry_active() && metal_muse_planar_q4k_n16_enabled();
    if (!use_sh_slot && rows <= 16 && need <= kQ4kWideXhBytes &&
        (metal_dense_a10_q4k_hoist_enabled() || q4k_n16_active)) {
        auto& wide = dense_a10_q4k_wide_scratch();
        if (!wide.ensure(stream)) return nullptr;
        return wide.xh_wide.load(std::memory_order_acquire);
    }
    if (use_sh_slot && rows <= 16 && need <= kQ4kWideM64FfnBytes && q4k_n16_active) {
        auto& wide64 = dense_a10_q4k_m64_scratch();
        if (!wide64.ensure(stream)) return nullptr;
        return wide64.xh_wide_ffn.load(std::memory_order_acquire);
    }
    return nullptr;
}

bool dense_a10_muse_q4k_try_hoist_many(const void* const* ws, const void* x_h, float* const* ys,
                                       const int* n_outs, int count, int ni, int rows,
                                       float scale, void* stream) {
    if (ni < 256 || (ni % 256) != 0 || !metal_dense_a10_q4k_hoist_enabled()) return false;
    const int q4k_max_r = metal_dense_a10_q4k_wide_enabled() ? 64 : 16;
    if (rows < 2 || rows > q4k_max_r) return false;
    return dispatch_q4k_hoist_many(ws, x_h, ys, n_outs, count, ni, rows, scale, stream);
}

bool dense_a10_muse_q4k_try_head_n16(const void* w, const void* x_h, float* y,
                                     int ni, int no, int rows, void* stream, bool& matched_n16) {
    matched_n16 = false;
    if (w && x_h && y && metal_planar_q4k_n16_registry_active()) {
        int64_t n_in_reg = 0, n_out_reg = 0;
        const void* base_reg = nullptr;
        if (metal_planar_pack_query_entry(w, &n_in_reg, &n_out_reg, &base_reg) == PlanarPackFormat::Q4_K_N16) {
            matched_n16 = true;
            if (base_reg != w || n_in_reg != ni || n_out_reg != no || rows < 1 || rows > 64) {
                return false;
            }
            return metal_dense_a10_q4k_n16_mul_f16(w, x_h, y, ni, no, rows, /*scale=*/1.0f, stream);
        }
    }
    return false;
}

}  // namespace metal_detail

bool metal_dense_a10_q4k_hoist_enabled() noexcept {
    if (!dense_a10_q4k_hoist_flag_on_impl()) return false;
    if (!metal_dense_a10_enabled()) return false;
    return dense_a10_q4k_hoist_ready();
}

void metal_dense_a10_q4k_hoist_set_override(int mode) noexcept {
    g_override_q4k_hoist.store(mode, std::memory_order_relaxed);
}


void metal_dense_a10_q4k_m5u_set_override(int mode) noexcept {
    g_override_q4k_m5u.store(mode, std::memory_order_relaxed);
}

bool metal_dense_a10_q4k_wide_enabled() noexcept {
    if (!dense_a10_q4k_wide_flag_on_impl()) return false;
    if (!metal_dense_a10_enabled()) return false;
    if (!metal_dense_a10_q4k_hoist_enabled()) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    return dense_a10_q4k_wide_ready();
}

void metal_dense_a10_q4k_wide_set_override(int v) noexcept {
    g_override_q4k_wide.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_q4k_hoist_gu_swiglu_supported(int gate_type, int up_type, int down_type,
                                                   int ni, int n_ff, int no_down, int rows) noexcept {
    if (!metal_dense_a10_q4k_hoist_enabled()) return false;
    if (gate_type != 12 || up_type != 12 || down_type != 12) return false;
    const int max_r = metal_dense_a10_q4k_wide_enabled() ? 64 : 16;
    if (rows < 2 || rows > max_r) return false;
    if (ni < 256 || (ni % 256) != 0 || ni > kQ4kHoistMaxNi) return false;
    if (n_ff < 256 || (n_ff % 256) != 0 || n_ff > kQ4kHoistMaxNi) return false;
    if (no_down < 1) return false;
    return true;
}

bool metal_dense_a10_q4k_hoist_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                             const float* x_f32, const void* xh_in,
                                             void* out_f16, int ni, int n_ff, int rows, void* stream) {
    metal_planar_q4k_n16_guard("metal_dense_a10_q4k_hoist_gu_swiglu_f16", 12, w_gate);
    metal_planar_q4k_n16_guard("metal_dense_a10_q4k_hoist_gu_swiglu_f16", 12, w_up);
    if (rows > 16 && rows <= 64 && metal_dense_a10_q4k_wide_enabled()) {
        return dispatch_q4k_wide_gu_swiglu_f16(w_gate, w_up, x_f32, xh_in, out_f16, ni, n_ff, rows, stream);
    }
    if (!metal_dense_a10_q4k_hoist_enabled()) return false;
    if (!w_gate || !w_up || !out_f16) return false;
    if (!xh_in && !x_f32) return false;
    if (rows < 2 || rows > 16 || ni < 256 || (ni % 256) != 0 || n_ff < 1) return false;
    if (((reinterpret_cast<uintptr_t>(w_gate) | reinterpret_cast<uintptr_t>(w_up)) & 15ULL) != 0ULL) {
        return false;
    }
    const void* xh = xh_in ? xh_in : metal_dense_a10_to_half(x_f32, ni, rows, stream, /*use_sh_slot=*/false);
    if (!xh || xh == out_f16) return false;

    const uint64_t row_bytes = quant::row_bytes(12, ni);
    if (row_bytes == 0ULL) return false;

    DenseA10Q4kHoistGuArgs a{};
    a.x_h = xh;
    a.w_gate = w_gate;
    a.w_up = w_up;
    a.out_f16 = out_f16;
    a.out_f32 = nullptr;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.n_ff = n_ff;
    a.rows = rows;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    const size_t w_bytes = size_t(row_bytes) * size_t(n_ff);
    const size_t out_bytes = size_t(rows) * size_t(n_ff) * 2ULL;
    const void* ptrs[4] = {xh, w_gate, w_up, out_f16};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {x_bytes, w_bytes, w_bytes, out_bytes};

    constexpr uint32_t kThreads = 256u;  // 2 * K_HALF = 8 SGs
    const uint32_t grid_x = uint32_t((n_ff + 15) / 16);
    const uint32_t m_tiles = uint32_t((rows + 15) / 16);
    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(
        kQ4kHoistLibName, metal_detail::kDenseA10Q4kHoistMsl, kQ4kHoistGuSwigluKernel,
        err, /*fast_math=*/true);
    if (!pipe || gpu::metal::max_threads(pipe) < kThreads) {
        return false;
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                      2ULL * w_bytes + x_bytes + out_bytes,
                                      4ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(n_ff));
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {grid_x, 1u, m_tiles}, {kThreads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, 4u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool metal_dense_a10_q4k_hoist_mul_f16(const void* w, const void* xh_in, float* y_f32,
                                       int ni, int no, int rows, float scale, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y_f32};
    const int n_outs[1] = {no};
    return dispatch_q4k_hoist_many(ws, xh_in, ys, n_outs, 1, ni, rows, scale, stream);
}

bool metal_dense_a10_q4k_n16_pipelines_ready() noexcept {
    if (!q4k_n16_hw_ready()) return false;
    static const bool ok = [] {
        try {
            struct Spec {
                const char* name;
                uint32_t min_threads;
            };
            static constexpr Spec kSpecs[] = {
                {kQ4kN16M1K4Kernel,          128u},
                {kQ4kN16M1K8Kernel,          256u},
                {kQ4kN16GuSwigluM1Kernel,    256u},
                {kQ4kN16Rw16x16K64K4Kernel,  128u},
                {kQ4kN16Rw16x16K64K8Kernel,  256u},
                {kQ4kN16Rw32x16K64K4Kernel,  128u},
                {kQ4kN16Rw32x16K64K8Kernel,  256u},
                {kQ4kN16Rw64x16K64K4Kernel,  128u},
                {kQ4kN16GuSwiglu16x16Kernel, 256u},
                {kQ4kN16GuSwiglu32x16Kernel, 256u},
                {kQ4kN16DqToF16Kernel,       128u},
            };
            std::string err;
            for (const auto& sp : kSpecs) {
                auto* pipe = strata::poly::metal_detail::pipeline(
                    kQ4kN16LibName, metal_detail::kDenseA10Q4kN16Msl, sp.name, err, /*fast_math=*/true);
                if (!pipe || gpu::metal::max_threads(pipe) < sp.min_threads) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_muse_q4k_w4_flag_on() noexcept {
    return muse_q4k_w4_flag_on_impl();
}

bool metal_muse_q4k_w4_enabled() noexcept {
    if (!muse_q4k_w4_flag_on_impl()) return false;
    if (!q4k_n16_hw_ready()) return false;
    return dense_a10_q4k_n16_w4_pipelines_ready();
}

void metal_muse_q4k_w4_set_override(int mode) noexcept {
    g_override_muse_q4k_w4.store(mode, std::memory_order_relaxed);
}

int metal_dense_a10_q4k_n16_max_rows(const metal_detail::MetalHwTopo& topo,
                                     bool autotune, bool force_m3) noexcept {
    if (autotune && !force_m3 &&
        metal_detail::is_apple10_pro_64g_tier(topo) &&
        !metal_detail::is_apple10_ultra_96g_tier(topo)) {
        return 384;
    }
    return 64;
}

int metal_dense_a10_q4k_n16_max_rows_now() noexcept {
    const auto& topo = metal_detail::hw_topo();
    if (metal_dense_a10_q4k_n16_max_rows(
            topo,
            metal_detail::metal_autotune_enabled(),
            metal_detail::metal_force_m3_enabled()) <= 64) {
        return 64;
    }
    if (!q4k_n16_hw_ready() ||
        !metal_planar_q4k_n16_registry_active() ||
        !metal_muse_planar_q4k_n16_flag_on() ||
        !metal_muse_q4k_w4_enabled() ||
        !dense_a10_q4k_n16_esg4_pipelines_ready()) {
        return 64;
    }
    return 384;
}

bool metal_dense_a10_q4k_n16_mul_many_f16(const void* const* ws, const void* x_half, float* const* ys,
                                          const int* n_outs, int count, int n_in, int rows,
                                          float scale, void* stream) {
    if (!q4k_n16_hw_ready()) return false;
    if (!ws || !x_half || !ys || !n_outs || count < 1 || count > 8) return false;
    const auto& topo = metal_detail::hw_topo();
    const bool autotune = metal_detail::metal_autotune_enabled();
    const bool force_m3 = metal_detail::metal_force_m3_enabled();
    const int max_rows = metal_dense_a10_q4k_n16_max_rows(topo, autotune, force_m3);
    if (rows < 1 || rows > max_rows || n_in < 256 || (n_in % 256) != 0 || n_in > kQ4kHoistMaxNi) return false;
    int64_t total_no = 0;
    bool all_no_aligned_64 = true;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] < 16 || (n_outs[j] % 16) != 0) return false;
        if ((n_outs[j] % 64) != 0) all_no_aligned_64 = false;
        total_no += int64_t(n_outs[j]);
    }
    if (total_no <= 0 || total_no > INT_MAX) return false;

    const bool w4_on = (rows >= 2) && metal_muse_q4k_w4_enabled();
    int base_kid = 0;
    const int kernel_id = metal_detail::dense_a10_q4k_n16_pick_mul_many_kid(
        topo, w4_on, count, n_in, total_no, rows, &base_kid, all_no_aligned_64,
        autotune && !force_m3);
    if (kernel_id <= 0) return false;
    if (kernel_id != base_kid) {
        if (metal_detail::dense_a10_q4k_n16_mul_many_f16_explicit(
                ws, x_half, ys, n_outs, count, n_in, rows, scale, kernel_id, stream)) {
            return true;
        }
    }
    if (base_kid <= 0) return false;
    return metal_detail::dense_a10_q4k_n16_mul_many_f16_explicit(
        ws, x_half, ys, n_outs, count, n_in, rows, scale, base_kid, stream);
}

bool metal_dense_a10_q4k_n16_mul_f16(const void* w, const void* x_half, float* y,
                                     int n_in, int n_out, int rows, float scale, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {n_out};
    return metal_dense_a10_q4k_n16_mul_many_f16(ws, x_half, ys, n_outs, 1, n_in, rows, scale, stream);
}

bool metal_dense_a10_q4k_n16_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                           const void* x_half, void* out_half,
                                           int n_in, int n_ff, int rows, void* stream) {
    if (!q4k_n16_hw_ready()) return false;
    if (!w_gate || !w_up || !x_half || !out_half) return false;
    const auto& topo = metal_detail::hw_topo();
    const bool autotune = metal_detail::metal_autotune_enabled();
    const bool force_m3 = metal_detail::metal_force_m3_enabled();
    const int max_rows = metal_dense_a10_q4k_n16_max_rows(topo, autotune, force_m3);
    if (rows < 1 || rows > max_rows || n_in < 256 || (n_in % 256) != 0 || n_in > kQ4kHoistMaxNi) return false;
    if (n_ff < 16 || (n_ff % 16) != 0) return false;
    const bool w4_candidate =
        (rows >= 2) && (!metal_detail::is_apple10_ultra_96g_tier(topo) || (rows >= 13 && rows <= 64));
    const bool w4_on = w4_candidate && metal_muse_q4k_w4_enabled();
    int base_kid = 0;
    const int kernel_id = metal_detail::dense_a10_q4k_n16_pick_gu_swiglu_kid(
        topo, w4_on, n_in, n_ff, rows, &base_kid, autotune && !force_m3);
    if (kernel_id <= 0) return false;
    if (kernel_id != base_kid) {
        if (metal_detail::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                w_gate, w_up, x_half, out_half, n_in, n_ff, rows, kernel_id, stream)) {
            return true;
        }
    }
    if (base_kid <= 0) return false;
    return metal_detail::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
        w_gate, w_up, x_half, out_half, n_in, n_ff, rows, base_kid, stream);
}


}  // namespace strata::poly
