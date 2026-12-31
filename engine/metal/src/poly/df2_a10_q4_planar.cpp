// metal/src/poly/df2_a10_q4_planar.cpp - Zero-VRAM TileQ4_0_N16_K128 Planar TK=64 0x6400
// Apple10 Metal 4 DFlash-2 GEMM & Fused Gate+Up+SwiGLU implementation.
// Compiled lazily ONLY on verified Apple10 Pro/Ultra tiers when df2_a10_q4 is active
// (or via explicit test override on Apple10), adding 0 B VRAM and +0 env switches.
#include "df2_a10_q4_planar.hpp"
#include "df2_a10_q4.hpp"
#include "df2_a10_q4_planar_msl.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kDf2A10Q4PlanarLibName = "poly_df2_a10_q4_planar";

constexpr const char* kProbe16Name = "df2_a10_q4_planar_probe_16";
constexpr const char* kProbe32Name = "df2_a10_q4_planar_probe_32";
constexpr const char* kProbe64Name = "df2_a10_q4_planar_probe_64";

constexpr const char* kGemm16x16K4Name = "df2_a10_q4_planar_16x16_k64_k4";
constexpr const char* kGemm16x16K8Name = "df2_a10_q4_planar_16x16_k64_k8";
constexpr const char* kGemm32x16K2Name = "df2_a10_q4_planar_32x16_k64_k2";
constexpr const char* kGemm32x16K4Name = "df2_a10_q4_planar_32x16_k64_k4";
constexpr const char* kGemm64x16K2Name = "df2_a10_q4_planar_64x16_k64_k2";

constexpr const char* kGu16x16Kh2Name = "df2_a10_q4_planar_gu_16x16_kh2";
constexpr const char* kGu32x16Kh2Name = "df2_a10_q4_planar_gu_32x16_kh2";
constexpr const char* kGu32x16Kh4Name = "df2_a10_q4_planar_gu_32x16_kh4";
constexpr const char* kGu64x16Kh2Name = "df2_a10_q4_planar_gu_64x16_kh2";

std::atomic<int> g_override_df2_a10_q4_planar{-1};
std::atomic<bool> g_df2_a10_q4_planar_probed{false};

struct Df2A10Q4PlanarArgs {
    const void* x_h = nullptr;
    const void* w[4]{};
    void* y[4]{};
    uint32_t no[4]{};
    uint32_t tile_off[5]{};
    int32_t ni = 0;
    int32_t rows = 0;
    int32_t count = 1;
    uint32_t pad = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(Df2A10Q4PlanarArgs) == 128, "Df2A10Q4PlanarArgs size mismatch");

struct Df2A10Q4PlanarGuArgs {
    const void* x_h = nullptr;
    const void* w_gate = nullptr;
    const void* w_up = nullptr;
    void* out_f16 = nullptr;
    int32_t ni = 0;
    int32_t n_ff = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(Df2A10Q4PlanarGuArgs) == 48, "Df2A10Q4PlanarGuArgs size mismatch");

struct Df2A10Q4PlanarProbeArgs {
    void* out = nullptr;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(Df2A10Q4PlanarProbeArgs) == 16, "Df2A10Q4PlanarProbeArgs size mismatch");

struct PlanarQ4Pipelines {
    bool ready = false;
    bool has_tm64 = false;
    MTL::ComputePipelineState* gemm_16x16_k4 = nullptr;
    MTL::ComputePipelineState* gemm_16x16_k8 = nullptr;
    MTL::ComputePipelineState* gemm_32x16_k2 = nullptr;
    MTL::ComputePipelineState* gemm_32x16_k4 = nullptr;
    MTL::ComputePipelineState* gemm_64x16_k2 = nullptr;
    MTL::ComputePipelineState* gu_16x16_kh2 = nullptr;
    MTL::ComputePipelineState* gu_32x16_kh2 = nullptr;
    MTL::ComputePipelineState* gu_32x16_kh4 = nullptr;
    MTL::ComputePipelineState* gu_64x16_kh2 = nullptr;
};

const PlanarQ4Pipelines& init_planar_q4_pipelines() noexcept {
    static const PlanarQ4Pipelines st = []() noexcept -> PlanarQ4Pipelines {
        PlanarQ4Pipelines out{};
        g_df2_a10_q4_planar_probed.store(true, std::memory_order_release);
        try {
            const char* src = kDf2A10Q4PlanarMslSource;
            auto compile = [&](const char* name, uint32_t min_thr) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = pipeline(kDf2A10Q4PlanarLibName, src, name, err, /*fast_math=*/true);
                if (!p || gpu::metal::max_threads(p) < min_thr) return nullptr;
                return p;
            };

            auto* probe_16 = compile(kProbe16Name, 32u);
            auto* probe_32 = compile(kProbe32Name, 32u);
            auto* probe_64 = compile(kProbe64Name, 32u);

            out.gemm_16x16_k4 = compile(kGemm16x16K4Name, 128u);
            out.gemm_16x16_k8 = compile(kGemm16x16K8Name, 256u);
            out.gemm_32x16_k2 = compile(kGemm32x16K2Name, 64u);
            out.gemm_32x16_k4 = compile(kGemm32x16K4Name, 128u);
            out.gu_16x16_kh2  = compile(kGu16x16Kh2Name, 128u);
            out.gu_32x16_kh2  = compile(kGu32x16Kh2Name, 128u);
            out.gu_32x16_kh4  = compile(kGu32x16Kh4Name, 256u);

            if (!probe_16 || !probe_32 ||
                !out.gemm_16x16_k4 || !out.gemm_16x16_k8 ||
                !out.gemm_32x16_k2 || !out.gemm_32x16_k4 ||
                !out.gu_16x16_kh2 || !out.gu_32x16_kh2 || !out.gu_32x16_kh4) {
                return PlanarQ4Pipelines{};
            }

            out.gemm_64x16_k2 = compile(kGemm64x16K2Name, 64u);
            out.gu_64x16_kh2  = compile(kGu64x16Kh2Name, 128u);

            // Process-lifetime RAII probe buffer: never call free_device() mid-process.
            struct ProbeBuf {
                void* ptr = nullptr;
                explicit ProbeBuf(size_t bytes) {
                    if (gpu::malloc_device_raw(&ptr, bytes) != gpu::kSuccess) ptr = nullptr;
                }
                ~ProbeBuf() {
                    if (ptr) {
                        gpu::device_synchronize();
                        gpu::free_device(ptr);
                    }
                }
            };
            constexpr size_t kProbeBytes = 64u;
            static ProbeBuf probe_buf(kProbeBytes);
            if (!probe_buf.ptr) return PlanarQ4Pipelines{};

            gpu::Stream probe_st = nullptr;
            if (gpu::stream_create(&probe_st) != gpu::kSuccess || !probe_st) {
                return PlanarQ4Pipelines{};
            }
            struct StreamGuard {
                gpu::Stream s = nullptr;
                ~StreamGuard() {
                    if (s) (void) gpu::stream_destroy(s);
                }
            } st_guard{probe_st};

            const void* ptrs[1] = {probe_buf.ptr};
            const gpu::metal::Access modes[1] = {gpu::metal::Access::W};
            const size_t sizes[1] = {kProbeBytes};
            auto run_probe = [&](MTL::ComputePipelineState* pr) -> bool {
                if (!pr) return false;
                uint32_t host_flag = 0u;
                Df2A10Q4PlanarProbeArgs pa{probe_buf.ptr, 0u, 0u};
                if (gpu::memset_async(probe_buf.ptr, 0, kProbeBytes, probe_st) != gpu::kSuccess ||
                    gpu::metal::dispatch(probe_st, pr, &pa, sizeof(pa),
                                         {1u, 1u, 1u}, {32u, 1u, 1u}, 0u,
                                         {ptrs, 1u, true, nullptr, modes, sizes}) != gpu::kSuccess ||
                    gpu::memcpy_async(&host_flag, probe_buf.ptr, sizeof(host_flag),
                                      gpu::kDeviceToHost, probe_st) != gpu::kSuccess ||
                    gpu::stream_synchronize(probe_st) != gpu::kSuccess) {
                    return false;
                }
                return host_flag == 1u;
            };

            if (!run_probe(probe_16) || !run_probe(probe_32)) {
                return PlanarQ4Pipelines{};
            }

            if (probe_64 && out.gemm_64x16_k2 && out.gu_64x16_kh2 && run_probe(probe_64)) {
                out.has_tm64 = true;
            } else {
                out.has_tm64 = false;
                out.gemm_64x16_k2 = nullptr;
                out.gu_64x16_kh2 = nullptr;
            }
            out.ready = true;
            return out;
        } catch (...) {
            return PlanarQ4Pipelines{};
        }
    }();
    return st;
}

inline Df2A10Q4PlanarGemmPlan make_gemm_plan(Df2A10Q4PlanarGemmKernel k) noexcept {
    switch (k) {
    case Df2A10Q4PlanarGemmKernel::k16x16_K64_K4: return {k, 16, 4, kGemm16x16K4Name};
    case Df2A10Q4PlanarGemmKernel::k16x16_K64_K8: return {k, 16, 8, kGemm16x16K8Name};
    case Df2A10Q4PlanarGemmKernel::k32x16_K64_K2: return {k, 32, 2, kGemm32x16K2Name};
    case Df2A10Q4PlanarGemmKernel::k32x16_K64_K4: return {k, 32, 4, kGemm32x16K4Name};
    case Df2A10Q4PlanarGemmKernel::k64x16_K64_K2: return {k, 64, 2, kGemm64x16K2Name};
    default: return {};
    }
}

inline Df2A10Q4PlanarGuPlan make_gu_plan(Df2A10Q4PlanarGuKernel k) noexcept {
    switch (k) {
    case Df2A10Q4PlanarGuKernel::k16x16_Kh2: return {k, 16, 2, kGu16x16Kh2Name};
    case Df2A10Q4PlanarGuKernel::k32x16_Kh2: return {k, 32, 2, kGu32x16Kh2Name};
    case Df2A10Q4PlanarGuKernel::k32x16_Kh4: return {k, 32, 4, kGu32x16Kh4Name};
    case Df2A10Q4PlanarGuKernel::k64x16_Kh2: return {k, 64, 2, kGu64x16Kh2Name};
    default: return {};
    }
}

inline MTL::ComputePipelineState* gemm_pipeline_for(const PlanarQ4Pipelines& p,
                                                    Df2A10Q4PlanarGemmKernel k) noexcept {
    switch (k) {
    case Df2A10Q4PlanarGemmKernel::k16x16_K64_K4: return p.gemm_16x16_k4;
    case Df2A10Q4PlanarGemmKernel::k16x16_K64_K8: return p.gemm_16x16_k8;
    case Df2A10Q4PlanarGemmKernel::k32x16_K64_K2: return p.gemm_32x16_k2;
    case Df2A10Q4PlanarGemmKernel::k32x16_K64_K4: return p.gemm_32x16_k4;
    case Df2A10Q4PlanarGemmKernel::k64x16_K64_K2: return p.gemm_64x16_k2;
    default: return nullptr;
    }
}

inline MTL::ComputePipelineState* gu_pipeline_for(const PlanarQ4Pipelines& p,
                                                  Df2A10Q4PlanarGuKernel k) noexcept {
    switch (k) {
    case Df2A10Q4PlanarGuKernel::k16x16_Kh2: return p.gu_16x16_kh2;
    case Df2A10Q4PlanarGuKernel::k32x16_Kh2: return p.gu_32x16_kh2;
    case Df2A10Q4PlanarGuKernel::k32x16_Kh4: return p.gu_32x16_kh4;
    case Df2A10Q4PlanarGuKernel::k64x16_Kh2: return p.gu_64x16_kh2;
    default: return nullptr;
    }
}

inline uint32_t load_u32_swiz_b0213(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    // [b0, b1, b2, b3] -> [b0, b2, b1, b3] for direct half2 magic-bias decode
    return (v & 0xFF0000FFu) | ((v & 0x0000FF00u) << 8u) | ((v & 0x00FF0000u) >> 8u);
}

// Exact bit-for-bit match to df2_bf16_to_q4_row in dflash2.metal:
//   d = mx / -8.0f (where mx is the first element with strictly greatest |v[i]|),
//   d_out = fp32_to_fp16(d),
//   inv = (d != 0.0f) ? (1.0f / d) : 0.0f,
//   q0 = clamp(int(v[i] * inv + 8.5f), 0, 15),
//   q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15).
inline void quantize_bf16_block_q4_0(const uint16_t* s, uint16_t& d_out, uint8_t qs_out[16]) noexcept {
    float v[32];
    float amax = 0.0f;
    float mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const uint32_t u = uint32_t(s[i]) << 16u;
        std::memcpy(&v[i], &u, sizeof(float));
        const float av = std::fabs(v[i]);
        if (av > amax) {
            amax = av;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    d_out = quant::fp32_to_fp16(d);
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float f0 = v[i] * inv + 8.5f;
        const float f1 = v[i + 16] * inv + 8.5f;
        const int q0 = std::isnan(f0) ? 0 : static_cast<int>(std::clamp(f0, 0.0f, 15.0f));
        const int q1 = std::isnan(f1) ? 0 : static_cast<int>(std::clamp(f1, 0.0f, 15.0f));
        qs_out[i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

void quantize_bf16_stripe_to_n16(const uint16_t* bf16_stripe, uint8_t* dst_stripe,
                                 size_t cols, size_t n_t) noexcept {
    for (size_t t = 0; t < n_t; ++t) {
        TileQ4_0_N16_K128 tile{};
        const size_t k_base = t << 7u;
        for (size_t np = 0; np < 8u; ++np) {
            const uint16_t* r0 = bf16_stripe + np * cols + k_base;
            const uint16_t* r1 = bf16_stripe + (np + 8u) * cols + k_base;

            uint16_t d0[4]{};
            uint16_t d1[4]{};
            uint8_t qs0[4][16]{};
            uint8_t qs1[4][16]{};
            for (size_t b = 0; b < 4u; ++b) {
                quantize_bf16_block_q4_0(r0 + b * 32u, d0[b], qs0[b]);
                quantize_bf16_block_q4_0(r1 + b * 32u, d1[b], qs1[b]);
            }

            tile.scales[np][0] = uint32_t(d0[0]) | (uint32_t(d0[1]) << 16u);
            tile.scales[np][1] = uint32_t(d0[2]) | (uint32_t(d0[3]) << 16u);
            tile.scales[np][2] = uint32_t(d1[0]) | (uint32_t(d1[1]) << 16u);
            tile.scales[np][3] = uint32_t(d1[2]) | (uint32_t(d1[3]) << 16u);

            for (size_t q_idx = 0; q_idx < 4u; ++q_idx) {
                const size_t slot = q_idx * 8u + np;
                const size_t qoff = q_idx * 4u;
                tile.qs_c0[slot][0] = load_u32_swiz_b0213(qs0[0] + qoff);
                tile.qs_c0[slot][1] = load_u32_swiz_b0213(qs0[1] + qoff);
                tile.qs_c0[slot][2] = load_u32_swiz_b0213(qs1[0] + qoff);
                tile.qs_c0[slot][3] = load_u32_swiz_b0213(qs1[1] + qoff);

                tile.qs_c1[slot][0] = load_u32_swiz_b0213(qs0[2] + qoff);
                tile.qs_c1[slot][1] = load_u32_swiz_b0213(qs0[3] + qoff);
                tile.qs_c1[slot][2] = load_u32_swiz_b0213(qs1[2] + qoff);
                tile.qs_c1[slot][3] = load_u32_swiz_b0213(qs1[3] + qoff);
            }
        }
        std::memcpy(dst_stripe + t * sizeof(TileQ4_0_N16_K128), &tile, sizeof(tile));
    }
}

bool launch_planar_gemm_plan(const PlanarQ4Pipelines& pipes, const Df2A10Q4PlanarGemmPlan& plan,
                             const void* const* ws, const void* x_h, float* const* ys,
                             const int* n_outs, int n_mats, int n_in, int ncols, void* stream) {
    if (plan.kernel == Df2A10Q4PlanarGemmKernel::kNone || plan.tm <= 0 || plan.k_sg <= 0) return false;
    MTL::ComputePipelineState* pipe = gemm_pipeline_for(pipes, plan.kernel);
    if (!pipe) return false;

    if (!ws || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 1 || n_in < 128 || (n_in % 128) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL) return false;

    Df2A10Q4PlanarArgs a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.rows = ncols;
    a.count = n_mats;
    a.tile_off[0] = 0u;

    const void* ptrs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * 2u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] < 16 || (n_outs[j] % 16) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        if ((reinterpret_cast<uintptr_t>(ys[j]) & 3ULL) != 0ULL) return false;
        const size_t w_b = df2_q4_planar_mat_bytes(n_outs[j], n_in);
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        a.w[j] = ws[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t(n_outs[j] / 16);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += w_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                      2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in));
    }

    const uint32_t m_tiles = uint32_t((ncols + plan.tm - 1) / plan.tm);
    dispatch_with_pipeline(pipe, a, stream, {total_tiles, 1u, m_tiles}, uint32_t(plan.k_sg * 32),
                           {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

bool launch_planar_gu_plan(const PlanarQ4Pipelines& pipes, const Df2A10Q4PlanarGuPlan& plan,
                           const void* w_gate, const void* w_up, const void* x_h, void* out_f16,
                           int n_in, int n_ff, int ncols, void* stream) {
    if (plan.kernel == Df2A10Q4PlanarGuKernel::kNone || plan.tm <= 0 || plan.k_half <= 0) return false;
    MTL::ComputePipelineState* pipe = gu_pipeline_for(pipes, plan.kernel);
    if (!pipe) return false;

    if (!w_gate || !w_up || !x_h || !out_f16 || out_f16 == x_h) return false;
    if (ncols < 1 || n_in < 128 || (n_in % 128) != 0 || n_ff < 16 || (n_ff % 16) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w_gate) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(w_up) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(out_f16) & 1ULL) != 0ULL) {
        return false;
    }

    Df2A10Q4PlanarGuArgs a{};
    a.x_h = x_h;
    a.w_gate = w_gate;
    a.w_up = w_up;
    a.out_f16 = out_f16;
    a.ni = n_in;
    a.n_ff = n_ff;
    a.rows = ncols;

    const size_t x_b = size_t(ncols) * size_t(n_in) * 2u;
    const size_t w_b = df2_q4_planar_mat_bytes(n_ff, n_in);
    const size_t o_b = size_t(ncols) * size_t(n_ff) * 2u;
    const void* ptrs[4] = {x_h, w_gate, w_up, out_f16};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {x_b, w_b, w_b, o_b};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, 2ULL * w_b,
                                      4ULL * uint64_t(ncols) * uint64_t(n_ff) * uint64_t(n_in));
    }

    const uint32_t grid_x = uint32_t(n_ff / 16);
    const uint32_t m_tiles = uint32_t((ncols + plan.tm - 1) / plan.tm);
    dispatch_with_pipeline(pipe, a, stream, {grid_x, 1u, m_tiles}, uint32_t(2 * plan.k_half * 32),
                           {ptrs, 4u, true, nullptr, modes, sizes});
    return true;
}

}  // namespace

bool df2_a10_q4_planar_policy_enabled(const MetalHwTopo& topo, bool autotune,
                                      bool force_m3, bool q4_flag_on) noexcept {
    if (!autotune || force_m3 || !q4_flag_on) return false;
    return is_apple10_pro_64g_tier(topo) || is_apple10_ultra_96g_tier(topo);
}

Df2A10Q4PlanarGemmPlan plan_df2_a10_q4_planar_gemm(const MetalHwTopo& topo, bool has_tm64,
                                                   int total_no, int n_in, int ncols) noexcept {
    if (total_no < 16 || (total_no % 16) != 0 || n_in < 128 || (n_in % 128) != 0 || ncols < 1) {
        return {};
    }
    const bool is_ultra = is_apple10_ultra_96g_tier(topo);
    const bool is_pro = !is_ultra && is_apple10_pro_64g_tier(topo);
    if (!is_pro && !is_ultra) return {};

    if (ncols <= 16) {
        if (is_ultra && total_no <= 2048 && (n_in % 256) == 0) {
            return make_gemm_plan(Df2A10Q4PlanarGemmKernel::k16x16_K64_K8);
        }
        return make_gemm_plan(Df2A10Q4PlanarGemmKernel::k16x16_K64_K4);
    }
    if (ncols <= 26) {
        return make_gemm_plan(Df2A10Q4PlanarGemmKernel::k32x16_K64_K4);
    }
    if (ncols <= 32) {
        return make_gemm_plan(Df2A10Q4PlanarGemmKernel::k32x16_K64_K2);
    }
    return make_gemm_plan(has_tm64 ? Df2A10Q4PlanarGemmKernel::k64x16_K64_K2
                                   : Df2A10Q4PlanarGemmKernel::k32x16_K64_K2);
}

Df2A10Q4PlanarGuPlan plan_df2_a10_q4_planar_gu(const MetalHwTopo& topo, bool has_tm64,
                                               int n_ff, int n_in, int ncols) noexcept {
    if (n_ff < 16 || (n_ff % 16) != 0 || n_in < 128 || (n_in % 128) != 0 || ncols < 1) {
        return {};
    }
    const bool is_ultra = is_apple10_ultra_96g_tier(topo);
    const bool is_pro = !is_ultra && is_apple10_pro_64g_tier(topo);
    if (!is_pro && !is_ultra) return {};

    if (is_ultra) {
        // Gate 0 on apple10-ultra-96g+: fused gu_32x16_kh4 wins at M=17..26; split planar GEMM +
        // df2_swiglu_quant is faster at M<=16, M=27..32, and M>=33.
        if (ncols >= 17 && ncols <= 26) {
            return make_gu_plan(Df2A10Q4PlanarGuKernel::k32x16_Kh4);
        }
        return {};
    }

    // Gate 0 on apple10-64g+: fused GU+SwiGLU wins across all M bands.
    if (ncols <= 16) {
        return make_gu_plan(Df2A10Q4PlanarGuKernel::k16x16_Kh2);
    }
    if (ncols <= 26) {
        return make_gu_plan(Df2A10Q4PlanarGuKernel::k32x16_Kh2);
    }
    if (ncols <= 32) {
        return make_gu_plan(Df2A10Q4PlanarGuKernel::k32x16_Kh4);
    }
    return make_gu_plan(has_tm64 ? Df2A10Q4PlanarGuKernel::k64x16_Kh2
                                 : Df2A10Q4PlanarGuKernel::k32x16_Kh2);
}

void set_metal_df2_a10_q4_planar_for_test(int mode) noexcept {
    g_override_df2_a10_q4_planar.store(mode, std::memory_order_relaxed);
}

bool df2_a10_q4_planar_pipelines_probed() noexcept {
    return g_df2_a10_q4_planar_probed.load(std::memory_order_acquire);
}

bool df2_a10_q4_planar_enabled() noexcept {
    const int ov = g_override_df2_a10_q4_planar.load(std::memory_order_relaxed);
    if (ov >= 0 && ov != 1) return false;
    if (metal_force_m3_enabled() || !gpu::metal::optimize()) return false;
    const MetalHwTopo& topo = hw_topo();
    if (!topo.is_apple10) return false;
    if (ov < 0) {
        if (!metal_autotune_enabled()) return false;
        if (!is_apple10_pro_64g_tier(topo) && !is_apple10_ultra_96g_tier(topo)) return false;
        if (!df2_a10_q4_enabled_impl()) return false;
    }
    return init_planar_q4_pipelines().ready;
}

bool df2_a10_q4_planar_has_tm64() noexcept {
    if (!df2_a10_q4_planar_enabled()) return false;
    return init_planar_q4_pipelines().has_tm64;
}

bool warm_df2_a10_q4_planar_pipelines() noexcept {
    if (metal_force_m3_enabled() || !gpu::metal::optimize() || !hw_topo().is_apple10) return false;
    return init_planar_q4_pipelines().ready;
}

void df2_bf16_to_tile_q4_n16_cpu(const uint16_t* bf16, uint8_t* dst, int64_t rows, int64_t cols) {
    if (!bf16 || !dst || rows < 16 || (rows % 16) != 0 || cols < 128 || (cols % 128) != 0) {
        throw std::invalid_argument("df2_bf16_to_tile_q4_n16_cpu: bad arguments");
    }
    const size_t n_stripes = static_cast<size_t>(rows / 16);
    const size_t n_t = static_cast<size_t>(cols / 128);
    const size_t cols_u = static_cast<size_t>(cols);
    const size_t src_stripe_elems = 16ULL * cols_u;
    const size_t dst_stripe_bytes = n_t * sizeof(TileQ4_0_N16_K128);

    const bool want_mt = (rows * cols >= (1LL << 20)) && (n_stripes >= 2ULL);
    size_t n_thr = 1ULL;
    if (want_mt) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_thr = std::min<size_t>({8ULL, static_cast<size_t>(hw > 0 ? hw : 4u), n_stripes});
    }

    auto worker = [&](size_t tid) noexcept {
        const size_t g0 = (n_stripes * tid) / n_thr;
        const size_t g1 = (n_stripes * (tid + 1ULL)) / n_thr;
        for (size_t g = g0; g < g1; ++g) {
            quantize_bf16_stripe_to_n16(bf16 + g * src_stripe_elems,
                                        dst + g * dst_stripe_bytes,
                                        cols_u, n_t);
        }
    };

    if (n_thr <= 1ULL) {
        worker(0ULL);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(n_thr - 1ULL);
    for (size_t tid = 1ULL; tid < n_thr; ++tid) {
        threads.emplace_back(worker, tid);
    }
    worker(0ULL);
    for (auto& th : threads) th.join();
}

bool dispatch_df2_a10_q4_planar(const void* const* ws, const void* x_h, float* const* ys,
                                const int* n_outs, int n_mats, int n_in, int ncols, void* stream) {
    if (metal_force_m3_enabled() || !gpu::metal::optimize()) return false;
    const MetalHwTopo& topo = hw_topo();
    if (!topo.is_apple10) return false;
    if (!n_outs || n_mats < 1 || n_mats > 3 || ncols < 1 || n_in < 128 || (n_in % 128) != 0) return false;

    int total_no = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (n_outs[j] < 16 || (n_outs[j] % 16) != 0) return false;
        total_no += n_outs[j];
    }

    const int ov = g_override_df2_a10_q4_planar.load(std::memory_order_relaxed);
    if (ov >= 0 && ov != 1) return false;
    if (ov < 0 && !metal_autotune_enabled()) return false;
    const bool tier_ok = is_apple10_pro_64g_tier(topo) || is_apple10_ultra_96g_tier(topo);
    if (!tier_ok && ov != 1) return false;

    const PlanarQ4Pipelines& pipes = init_planar_q4_pipelines();
    if (!pipes.ready) return false;

    Df2A10Q4PlanarGemmPlan plan = plan_df2_a10_q4_planar_gemm(topo, pipes.has_tm64, total_no, n_in, ncols);
    if (plan.kernel == Df2A10Q4PlanarGemmKernel::kNone && ov == 1) {
        // Test override on a non-whitelisted Apple10 SKU: follow the Pro schedule.
        if (ncols <= 16) plan = make_gemm_plan(Df2A10Q4PlanarGemmKernel::k16x16_K64_K4);
        else if (ncols <= 26) plan = make_gemm_plan(Df2A10Q4PlanarGemmKernel::k32x16_K64_K4);
        else if (ncols <= 32) plan = make_gemm_plan(Df2A10Q4PlanarGemmKernel::k32x16_K64_K2);
        else plan = make_gemm_plan(pipes.has_tm64 ? Df2A10Q4PlanarGemmKernel::k64x16_K64_K2
                                                  : Df2A10Q4PlanarGemmKernel::k32x16_K64_K2);
    }
    return launch_planar_gemm_plan(pipes, plan, ws, x_h, ys, n_outs, n_mats, n_in, ncols, stream);
}

bool dispatch_df2_a10_q4_planar_gu_swiglu(const void* w_gate, const void* w_up,
                                          const void* x_h, void* out_f16,
                                          int n_in, int n_ff, int ncols, void* stream) {
    if (metal_force_m3_enabled() || !gpu::metal::optimize()) return false;
    const MetalHwTopo& topo = hw_topo();
    if (!topo.is_apple10) return false;
    if (ncols < 1 || n_in < 128 || (n_in % 128) != 0 || n_ff < 16 || (n_ff % 16) != 0) return false;

    const int ov = g_override_df2_a10_q4_planar.load(std::memory_order_relaxed);
    if (ov >= 0 && ov != 1) return false;
    if (ov < 0 && !metal_autotune_enabled()) return false;
    const bool tier_ok = is_apple10_pro_64g_tier(topo) || is_apple10_ultra_96g_tier(topo);
    if (!tier_ok && ov != 1) return false;

    const PlanarQ4Pipelines& pipes = init_planar_q4_pipelines();
    if (!pipes.ready) return false;

    Df2A10Q4PlanarGuPlan plan = plan_df2_a10_q4_planar_gu(topo, pipes.has_tm64, n_ff, n_in, ncols);
    if (plan.kernel == Df2A10Q4PlanarGuKernel::kNone && !tier_ok && ov == 1) {
        if (ncols <= 16) plan = make_gu_plan(Df2A10Q4PlanarGuKernel::k16x16_Kh2);
        else if (ncols <= 26) plan = make_gu_plan(Df2A10Q4PlanarGuKernel::k32x16_Kh2);
        else if (ncols <= 32) plan = make_gu_plan(Df2A10Q4PlanarGuKernel::k32x16_Kh4);
        else plan = make_gu_plan(pipes.has_tm64 ? Df2A10Q4PlanarGuKernel::k64x16_Kh2
                                                : Df2A10Q4PlanarGuKernel::k32x16_Kh2);
    }
    return launch_planar_gu_plan(pipes, plan, w_gate, w_up, x_h, out_f16, n_in, n_ff, ncols, stream);
}

bool dispatch_df2_a10_q4_planar_explicit(Df2A10Q4PlanarGemmKernel kernel,
                                         const void* const* ws, const void* x_h, float* const* ys,
                                         const int* n_outs, int n_mats, int n_in, int ncols, void* stream) {
    if (metal_force_m3_enabled() || !gpu::metal::optimize() || !hw_topo().is_apple10) return false;
    const PlanarQ4Pipelines& pipes = init_planar_q4_pipelines();
    if (!pipes.ready) return false;
    return launch_planar_gemm_plan(pipes, make_gemm_plan(kernel), ws, x_h, ys, n_outs, n_mats, n_in, ncols, stream);
}

bool dispatch_df2_a10_q4_planar_gu_explicit(Df2A10Q4PlanarGuKernel kernel,
                                            const void* w_gate, const void* w_up,
                                            const void* x_h, void* out_f16,
                                            int n_in, int n_ff, int ncols, void* stream) {
    if (metal_force_m3_enabled() || !gpu::metal::optimize() || !hw_topo().is_apple10) return false;
    const PlanarQ4Pipelines& pipes = init_planar_q4_pipelines();
    if (!pipes.ready) return false;
    return launch_planar_gu_plan(pipes, make_gu_plan(kernel), w_gate, w_up, x_h, out_f16, n_in, n_ff, ncols, stream);
}

}  // namespace strata::poly::metal_detail
