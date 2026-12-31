// metal/src/poly/df2_a10_q4_planar.hpp - Zero-VRAM TileQ4_0_N16_K128 Planar TK=64 0x6400
// Apple10 Metal 4 DFlash-2 GEMM & Fused Gate+Up+SwiGLU interface.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

struct MetalHwTopo;

// Zero-VRAM TileQ4_0_N16_K128 binary tile:
// 16 rows x 128 elems = 64 GGML Q4_0 blocks = 1,152 bytes = 72 x uint4 = 9 x 128B cache lines.
struct alignas(16) TileQ4_0_N16_K128 {
    uint32_t scales[8][4];   // 128 B: tile[np].xy = half4(d(np, b0..b3)), .zw = half4(d(np+8, b0..b3))
    uint32_t qs_c0[32][4];   // 512 B: k=0..63   (blocks b0 & b1), slot = q*8 + np, pre-swiz [b0,b2,b1,b3]
    uint32_t qs_c1[32][4];   // 512 B: k=64..127 (blocks b2 & b3), slot = q*8 + np, pre-swiz [b0,b2,b1,b3]
};
static_assert(sizeof(TileQ4_0_N16_K128) == 1152u, "TileQ4_0_N16_K128 must be exactly 1,152 bytes");
static_assert(sizeof(TileQ4_0_N16_K128) == 16ULL * 4ULL * 18ULL,
              "TileQ4_0_N16_K128 must add strictly 0 B extra persistent VRAM vs Q4_0");
static_assert((sizeof(TileQ4_0_N16_K128) % 128ULL) == 0ULL,
              "TileQ4_0_N16_K128 must be 128-byte cache-line aligned");

inline constexpr size_t df2_q4_planar_mat_bytes(int64_t rows, int64_t cols) noexcept {
    return static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 128) * sizeof(TileQ4_0_N16_K128);
}

enum class Df2A10Q4PlanarGemmKernel : int {
    kNone = 0,
    k16x16_K64_K4,
    k16x16_K64_K8,
    k32x16_K64_K2,
    k32x16_K64_K4,
    k64x16_K64_K2,
};

struct Df2A10Q4PlanarGemmPlan {
    Df2A10Q4PlanarGemmKernel kernel = Df2A10Q4PlanarGemmKernel::kNone;
    int tm = 0;
    int k_sg = 0;
    const char* name = nullptr;
};

enum class Df2A10Q4PlanarGuKernel : int {
    kNone = 0,
    k16x16_Kh2,
    k32x16_Kh2,
    k32x16_Kh4,
    k64x16_Kh2,
};

struct Df2A10Q4PlanarGuPlan {
    Df2A10Q4PlanarGuKernel kernel = Df2A10Q4PlanarGuKernel::kNone;
    int tm = 0;
    int k_half = 0;
    const char* name = nullptr;
};

/// Pure hardware-tier policy predicate (zero GPU / pipeline side effects).
bool df2_a10_q4_planar_policy_enabled(const MetalHwTopo& topo, bool autotune,
                                      bool force_m3, bool q4_flag_on) noexcept;

/// Pure host kernel selector for TileQ4_0_N16_K128 GEMM across verified Apple10 Pro/Ultra tiers.
Df2A10Q4PlanarGemmPlan plan_df2_a10_q4_planar_gemm(const MetalHwTopo& topo, bool has_tm64,
                                                   int total_no, int n_in, int ncols) noexcept;

/// Pure host kernel selector for fused TileQ4_0_N16_K128 Gate+Up+SwiGLU -> FP16.
Df2A10Q4PlanarGuPlan plan_df2_a10_q4_planar_gu(const MetalHwTopo& topo, bool has_tm64,
                                               int n_ff, int n_in, int ncols) noexcept;

/// Test-only runtime override (-1 = auto tier whitelist, 0 = force off, 1 = force on on Apple10).
void set_metal_df2_a10_q4_planar_for_test(int mode) noexcept;

/// Diagnostic: true once the lazy "poly_df2_a10_q4_planar" library / startup probes have run.
bool df2_a10_q4_planar_pipelines_probed() noexcept;

/// True when TileQ4_0_N16_K128 planar Q4_0 DFlash-2 is enabled on this host and startup probes pass.
bool df2_a10_q4_planar_enabled() noexcept;

/// True when optional TM=64 planar Q4_0 kernels compiled and passed the TM=64 layout probe.
bool df2_a10_q4_planar_has_tm64() noexcept;

/// Pre-compile and validate all needed "poly_df2_a10_q4_planar" pipelines before Metal ICB capture.
bool warm_df2_a10_q4_planar_pipelines() noexcept;

/// Direct CPU BF16 -> TileQ4_0_N16_K128 quantizer/packer (0 B extra VRAM, bit-exact with
/// df2_bf16_to_q4_row in dflash2.metal). Multi-threaded over N16 stripes when rows*cols >= 1M.
void df2_bf16_to_tile_q4_n16_cpu(const uint16_t* bf16, uint8_t* dst, int64_t rows, int64_t cols);

/// Single-dispatch TileQ4_0_N16_K128 GEMM (n_mats in [1, 3], ncols >= 1, no[j] % 16 == 0, n_in % 128 == 0).
bool dispatch_df2_a10_q4_planar(const void* const* ws, const void* x_h, float* const* ys,
                                const int* n_outs, int n_mats, int n_in, int ncols, void* stream);

/// Single-dispatch fused TileQ4_0_N16_K128 Gate+Up+SwiGLU -> FP16 (n_ff % 16 == 0, n_in % 128 == 0).
/// Returns false cleanly (without dispatching) when tier policy prefers split GEMM + swiglu_quant
/// or when disabled / shape guard fails.
bool dispatch_df2_a10_q4_planar_gu_swiglu(const void* w_gate, const void* w_up,
                                          const void* x_h, void* out_f16,
                                          int n_in, int n_ff, int ncols, void* stream);

/// Test hooks: explicit kernel dispatchers for parity testing all 9 validated kernels.
bool dispatch_df2_a10_q4_planar_explicit(Df2A10Q4PlanarGemmKernel kernel,
                                         const void* const* ws, const void* x_h, float* const* ys,
                                         const int* n_outs, int n_mats, int n_in, int ncols, void* stream);

bool dispatch_df2_a10_q4_planar_gu_explicit(Df2A10Q4PlanarGuKernel kernel,
                                            const void* w_gate, const void* w_up,
                                            const void* x_h, void* out_f16,
                                            int n_in, int n_ff, int ncols, void* stream);

}  // namespace strata::poly::metal_detail
