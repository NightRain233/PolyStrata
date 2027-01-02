// metal/src/poly/gr_a10_b32.metal - Apple10 Metal 4 atomic-free Split-K=8 TM=32 Gated Residual
// (TileQ8_0_K8, rows in [17, 64] by default or [17, 127] with STRATA_METAL_GR_A10_B32_R127=1):
//   - poly_a10_gr_b32_norm_write_h_{a0,a1}: single-pass register-resident RMSNorm (+optional in-place
//     residual apply) -> FP16 xn_h
//   - poly_a10_gr_b32_down_sk8_k8: atomic-free Split-K=8 TM=32 (acc0+acc1 sharing one rw load)
//     TileQ8_0_K8 down + optional inject -> FP32 down_part[8, rows, hc_lr (+ hc)]
//   - poly_a10_gr_b32_up_reduce_sk8_k8: prologue-fused 8-way balanced reduction + SiLU into
//     16 KiB s_lo + TM=32 (acc0+acc1 sharing one w_up load) + 4-stream gated mean -> FP32 out_mixed
//     (+ optional clamped FP16 out_xh) + inline tg.x==0 8-way inject reduction -> out_inj (24 KiB TGSM)
//   - poly_a10_gr_b32_down_sk8_devlo_k8 (opt-in STRATA_METAL_GR_A10_B32_DEVLO=1): same SK=8 down GEMM
//     plus self-resetting last-TG epilogue writing clamped SiLU FP16 lo_h (and out_inj) once per tile
//   - poly_a10_gr_b32_up_devlo_16_k2_k8 (opt-in STRATA_METAL_GR_A10_B32_DEVLO=1): reads device lo_h
//     directly (0 down_part read, 0 s_lo TGSM, 8 KiB gate TGSM) -> FP32 out_mixed (+ optional out_xh)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Clamped sigmoid safe under MTL::MathModeFast (exp(80) stays finite in FP32).
static inline float4 gr_b32_fast_sig4(float4 x) {
    return 1.0f / (1.0f + metal::fast::exp(clamp(-x, float4(-80.0f), float4(80.0f))));
}

struct GrB32NormArgs {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device half* xn_h;
    int n_embd;
    int rows;
    float eps;
    int pad;
};
static_assert(sizeof(GrB32NormArgs) == 56, "GrB32NormArgs size mismatch");

struct GrB32NormMcArgs {
    device float* r_io;
    device const float* sh_fo;
    device const float* sg;
    device const float* moe_d;
    device const float* moe_w;
    device const float* prev_inj;
    device const float* w_norm;
    device half* xn_h;
    int n_embd;
    int n_used;
    int rows;
    float eps;
};
static_assert(sizeof(GrB32NormMcArgs) == 80, "GrB32NormMcArgs size mismatch");

struct GrB32DownSk8Args {
    device const uchar* w_down;
    device const uchar* w_inj;
    device half* xn_h;
    device float* down_part;   // [8, rows, hc_lr] + optional [8, rows, hc]
    ulong row_bytes;
    int hc_dim;
    int hc_lr;
    int hc;
    int rows;
    int has_inj;
    int pad;
};
static_assert(sizeof(GrB32DownSk8Args) == 64, "GrB32DownSk8Args size mismatch");

struct GrB32UpReduceSk8Args {
    device const uchar* w_up;
    device const float* down_part;
    device const half* xn_h;
    device float* out_mixed;
    device half* out_xh;
    device float* out_inj;
    ulong row_bytes;
    int n_embd;
    int hc_lr;
    int hc;
    int rows;
};
static_assert(sizeof(GrB32UpReduceSk8Args) == 72, "GrB32UpReduceSk8Args size mismatch");

struct GrB32DownSk8DevloArgs {
    device const uchar* w_down;
    device const uchar* w_inj;
    device half* xn_h;
    coherent(device) device float* down_part;   // [8, rows, hc_lr] + optional [8, rows, hc]
    device half* lo_h;                          // [rows, hc_lr]
    device atomic_uint* tile_done;              // [ceil(max_rows/32) * 17 * 32], 128 B stride, self-resetting
    device float* out_inj;                      // [rows, hc], nullable
    ulong row_bytes;
    int hc_dim;
    int hc_lr;
    int hc;
    int rows;
    int has_inj;
    int pad;
};
static_assert(sizeof(GrB32DownSk8DevloArgs) == 88, "GrB32DownSk8DevloArgs size mismatch");

struct GrB32UpDevloArgs {
    device const uchar* w_up;
    device half* lo_h;  // strictly read-only (non-const only for tensor<device half, ...> ctor; host binds const void* + Access::R)
    device const half* xn_h;
    device float* out_mixed;
    device half* out_xh;
    ulong row_bytes;
    int n_embd;
    int hc_lr;
    int hc;
    int rows;
};
static_assert(sizeof(GrB32UpDevloArgs) == 64, "GrB32UpDevloArgs size mismatch");

union GrB32DownRedTgsm {
    float f[4][256];
    float4 f4[4][64];
};
static_assert(sizeof(GrB32DownRedTgsm) == 4096, "GrB32DownRedTgsm must be 4 KiB");

union GrB32UpLoTgsm {
    half lo[32 * 256];
    half4 lo4[32 * 64];
    float4 align16;
};
static_assert(sizeof(GrB32UpLoTgsm) == 16384, "GrB32UpLoTgsm must be 16 KiB");

// ---- Kernel 1: Single-Pass Register-Resident RMSNorm (+ Optional In-Place Residual Write) -> FP16 xn_h ----
// Grid: {rows, 4, 1}, Threads: 256 (8 warps). Compiled with fast_math=false.
template <bool APPLY>
kernel void poly_a10_gr_b32_norm_write_h(constant GrB32NormArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[8];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const uint t = tg.x;
    const uint c = tg.y;
    const ulong hc_dim = ulong(n_embd) * 4ul;

    device float* r_row = a.r_io + ulong(t) * hc_dim + ulong(c) * ulong(n_embd);
    device const float* bo_row = APPLY ? (a.block_out + ulong(t) * ulong(n_embd)) : nullptr;
    device const float* wn_c = a.w_norm + ulong(c) * ulong(n_embd);
    device half4* dst4 = reinterpret_cast<device half4*>(
        a.xn_h + (ulong(t) * 4ul + ulong(c)) * ulong(n_embd));
    const float gwt = APPLY ? (2.0f / (1.0f + exp(-a.prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f))) : 0.0f;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    float ss = 0.0f;
    if (n4 <= 1024u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
                *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            }
            cached[k] = v;
            ss += dot(v, v);
        }
        const float wsum = simd_sum(ss);
        if (lane == 0u) s_part[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3])) +
                               ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
        const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        if (APPLY) {
            const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
            v = fma(b, gwt, v);
            *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
        }
        ss += dot(v, v);
    }
    const float wsum = simd_sum(ss);
    if (lane == 0u) s_part[warp] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3])) +
                           ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
        dst4[i4] = half4(clamp((v * rs) * wn, float4(-65504.0f), float4(65504.0f)));
    }
}

template [[host_name("poly_a10_gr_b32_norm_write_h_a0")]]
kernel decltype(poly_a10_gr_b32_norm_write_h<false>) poly_a10_gr_b32_norm_write_h<false>;
template [[host_name("poly_a10_gr_b32_norm_write_h_a1")]]
kernel decltype(poly_a10_gr_b32_norm_write_h<true>) poly_a10_gr_b32_norm_write_h<true>;

// ---- Kernel 1b: Fused MoE Combine + In-Place Residual Write + RMSNorm -> FP16 xn_h (c4 grid) ----
// Grid: {rows, 4, 1}, Threads: 256 (8 warps). Compiled strictly with fast_math=false.
// Used for rows < 64 (or n_embd > 2048); matches q4_moe_combine_gr_write + norm_write_h_a0 within <=1 ULP on r_io (strict fast_math=false vs fast_math=true epilogue).
kernel void poly_a10_gr_b32_norm_write_h_mc_c4(constant GrB32NormMcArgs& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[8];
    const int n_embd = a.n_embd;
    const int n_used = a.n_used;
    const uint n4 = uint(n_embd) >> 2u;
    const uint t = tg.x;
    const uint c = tg.y;
    const ulong hc_dim = ulong(n_embd) * 4ul;
    const ulong first = ulong(t) * ulong(n_used);

    device float* r_row = a.r_io + ulong(t) * hc_dim + ulong(c) * ulong(n_embd);
    device const float* sh_row = a.sh_fo + ulong(t) * ulong(n_embd);
    device const float* wn_c = a.w_norm + ulong(c) * ulong(n_embd);
    device half4* dst4 = reinterpret_cast<device half4*>(
        a.xn_h + (ulong(t) * 4ul + ulong(c)) * ulong(n_embd));
    const float sh_sig = 1.0f / (1.0f + exp(-a.sg[t]));
    const float gwt = 2.0f * (1.0f / (1.0f + exp(-a.prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f)));
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    float ss = 0.0f;
    if (n4 <= 1024u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 sh4 = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u));
            float4 s4 = float4(0.0f);
            for (int e = 0; e < n_used; ++e) {
                const float we = a.moe_w[first + ulong(e)];
                const float4 de = float4(*reinterpret_cast<device const packed_float4*>(
                    a.moe_d + (first + ulong(e)) * ulong(n_embd) + i4 * 4u));
                s4 = fma(float4(we), de, s4);
            }
            const float4 fo4 = sh4 * sh_sig + s4;
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            v = fma(fo4, float4(gwt), v);
            *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            cached[k] = v;
            ss += dot(v, v);
        }
        const float wsum = simd_sum(ss);
        if (lane == 0u) s_part[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3])) +
                               ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
        const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 sh4 = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u));
        float4 s4 = float4(0.0f);
        for (int e = 0; e < n_used; ++e) {
            const float we = a.moe_w[first + ulong(e)];
            const float4 de = float4(*reinterpret_cast<device const packed_float4*>(
                a.moe_d + (first + ulong(e)) * ulong(n_embd) + i4 * 4u));
            s4 = fma(float4(we), de, s4);
        }
        const float4 fo4 = sh4 * sh_sig + s4;
        float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        v = fma(fo4, float4(gwt), v);
        *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
        ss += dot(v, v);
    }
    const float wsum = simd_sum(ss);
    if (lane == 0u) s_part[warp] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3])) +
                           ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
        dst4[i4] = half4(clamp((v * rs) * wn, float4(-65504.0f), float4(65504.0f)));
    }
}

// ---- Kernel 1c: Fused MoE Combine + In-Place Residual Write + RMSNorm -> FP16 xn_h (c1 grid) ----
// Grid: {rows, 1, 1}, Threads: 256 (8 warps). Compiled strictly with fast_math=false.
// Used for rows >= 64 when n_embd <= 2048 (n4 <= 512): reads sh_fo[t] and moe_d[t, 0..n_used-1]
// strictly once into registers across all 4 streams (4x less MoE read bandwidth).
kernel void poly_a10_gr_b32_norm_write_h_mc_c1(constant GrB32NormMcArgs& a [[buffer(0)]],
                                               uint tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[4][8];
    const int n_embd = a.n_embd;
    const int n_used = a.n_used;
    const uint n4 = uint(n_embd) >> 2u;
    if (n4 > 512u) return;

    const uint t = tg;
    const ulong hc_dim = ulong(n_embd) * 4ul;
    const ulong first = ulong(t) * ulong(n_used);
    device const float* sh_row = a.sh_fo + ulong(t) * ulong(n_embd);
    const float sh_sig = 1.0f / (1.0f + exp(-a.sg[t]));
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    float4 fo_c[2];
    for (uint i4 = tid, k = 0u; i4 < n4; i4 += 256u, ++k) {
        const float4 sh4 = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u));
        float4 s4 = float4(0.0f);
        for (int e = 0; e < n_used; ++e) {
            const float we = a.moe_w[first + ulong(e)];
            const float4 de = float4(*reinterpret_cast<device const packed_float4*>(
                a.moe_d + (first + ulong(e)) * ulong(n_embd) + i4 * 4u));
            s4 = fma(float4(we), de, s4);
        }
        fo_c[k] = sh4 * sh_sig + s4;
    }

    for (uint c = 0u; c < 4u; ++c) {
        device float* r_row = a.r_io + ulong(t) * hc_dim + ulong(c) * ulong(n_embd);
        device const float* wn_c = a.w_norm + ulong(c) * ulong(n_embd);
        device half4* dst4 = reinterpret_cast<device half4*>(
            a.xn_h + (ulong(t) * 4ul + ulong(c)) * ulong(n_embd));
        const float gwt = 2.0f * (1.0f / (1.0f + exp(-a.prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f)));

        float ss = 0.0f;
        float4 cached[2];
        for (uint i4 = tid, k = 0u; i4 < n4; i4 += 256u, ++k) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            v = fma(fo_c[k], float4(gwt), v);
            *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            cached[k] = v;
            ss += dot(v, v);
        }
        const float wsum = simd_sum(ss);
        if (lane == 0u) s_part[c][warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_ss = ((s_part[c][0] + s_part[c][1]) + (s_part[c][2] + s_part[c][3])) +
                               ((s_part[c][4] + s_part[c][5]) + (s_part[c][6] + s_part[c][7]));
        const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
        for (uint i4 = tid, k = 0u; i4 < n4; i4 += 256u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-65504.0f), float4(65504.0f)));
        }
    }
}

// ---- Kernel 2: Atomic-Free Split-K (SK=8) TM=32 TileQ8_0_K8 GR Down + Inject ----
// acc0 + acc1 share one rw decode per K-step; requires hc_dim % 2048 == 0.
// Grid: {hc_lr/16 + has_inj, 8, ceil(rows / 32)}, Threads: 128 (K_SG=4).
template <typename DownPartPtr, typename DownPart4Ptr>
static inline bool gr_b32_down_sk8_body(device const uchar* w_down,
                                        device const uchar* w_inj,
                                        device half* xn_h,
                                        DownPartPtr down_part,
                                        ulong row_bytes,
                                        int hc_dim, int hc_lr, int hc,
                                        int rows, int has_inj,
                                        uint3 tg, ushort sg, ushort lane,
                                        threadgroup GrB32DownRedTgsm& red) {
    constexpr int K_SG = 4;
    const int lr_tiles = hc_lr >> 4;
    const bool is_inj = (int(tg.x) >= lr_tiles);
    if (is_inj && (has_inj == 0 || int(tg.x) > lr_tiles)) return false;

    const int r0 = int(tg.z) * 32;
    const int rows_rem = rows - r0;
    if (rows_rem <= 0) return false;
    const int rows0 = min(16, rows_rem);
    const int rows1 = max(0, min(16, rows_rem - 16));

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int pairs_per_split = hc_dim >> 11;
    const int p_start = split_id * pairs_per_split;
    const int p_end = p_start + pairs_per_split;

    device const uchar* w_base = is_inj
                                     ? ((w_inj != nullptr) ? w_inj : (w_down + ulong(hc_lr) * row_bytes))
                                     : w_down;
    const int n0 = is_inj ? 0 : (int(tg.x) * 16);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        xn_h + ulong(r0) * ulong(hc_dim), dextents<int32_t, 2>(hc_dim, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        xn_h + ulong(r0 + (rows1 > 0 ? 16 : 0)) * ulong(hc_dim),
        dextents<int32_t, 2>(hc_dim, max(1, rows1)));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + int(ix0[1]);
        const int ncol1 = n0 + int(ix1[1]);
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const bool v0 = !is_inj || (ncol0 < hc);
        const bool v1 = !is_inj || (ncol1 < hc);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;

#define GR_B32_DOWN_RUN(FULL_TILE, HAS_R1)                                                                \
        {                                                                                                 \
            constexpr bool kFull = (FULL_TILE);                                                           \
            constexpr bool kR1 = (HAS_R1);                                                                \
            if (p_start < p_end) {                                                                        \
                const int sb0 = p_start >> 2;                                                             \
                const uint p0 = uint(p_start & 3);                                                        \
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb0) * 272ul); \
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb0) * 272ul); \
                uint4 u0 = uint4(0u), u1 = uint4(0u);                                                     \
                half2 d0 = half2(0.0h), d1 = half2(0.0h);                                                 \
                if constexpr (kFull) {                                                                    \
                    u0 = t0[4u * p0 + q0];                                                                \
                    u1 = t1[4u * p0 + q1];                                                                \
                    d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0];                              \
                    d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0];                              \
                } else {                                                                                  \
                    if (v0) {                                                                             \
                        u0 = t0[4u * p0 + q0];                                                            \
                        d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0];                          \
                    }                                                                                     \
                    if (v1) {                                                                             \
                        u1 = t1[4u * p0 + q1];                                                            \
                        d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0];                          \
                    }                                                                                     \
                }                                                                                         \
                for (int p_abs = p_start; p_abs < p_end; ++p_abs) {                                       \
                    uint4 u0_n = uint4(0u), u1_n = uint4(0u);                                             \
                    half2 d0_n = half2(0.0h), d1_n = half2(0.0h);                                         \
                    const int p_nxt = p_abs + 1;                                                          \
                    if (p_nxt < p_end) {                                                                  \
                        const int sb_n = p_nxt >> 2;                                                      \
                        const uint pn = uint(p_nxt & 3);                                                  \
                        device const uint4* t0_n =                                                        \
                            reinterpret_cast<device const uint4*>(wrow0 + ulong(sb_n) * 272ul);           \
                        device const uint4* t1_n =                                                        \
                            reinterpret_cast<device const uint4*>(wrow1 + ulong(sb_n) * 272ul);           \
                        if constexpr (kFull) {                                                            \
                            u0_n = t0_n[4u * pn + q0];                                                    \
                            u1_n = t1_n[4u * pn + q1];                                                    \
                            d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn];                  \
                            d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn];                  \
                        } else {                                                                          \
                            if (v0) {                                                                     \
                                u0_n = t0_n[4u * pn + q0];                                                \
                                d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn];              \
                            }                                                                             \
                            if (v1) {                                                                     \
                                u1_n = t1_n[4u * pn + q1];                                                \
                                d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn];              \
                            }                                                                             \
                        }                                                                                 \
                    }                                                                                     \
                    {                                                                                     \
                        const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x;                             \
                        const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x;                             \
                        const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x;                             \
                        const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x;                             \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;                    \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;                   \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;                    \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;                   \
                        const int kk0 = p_abs << 6;                                                       \
                        auto mA0 = tX0.slice(kk0, 0);                                                     \
                        op.run(mA0, rw, acc0);                                                            \
                        if constexpr (kR1) {                                                              \
                            auto mA1 = tX1.slice(kk0, 0);                                                 \
                            op.run(mA1, rw, acc1);                                                        \
                        }                                                                                 \
                    }                                                                                     \
                    {                                                                                     \
                        const half4 w0a = half4(as_type<char4>(u0.z)) * d0.y;                             \
                        const half4 w0b = half4(as_type<char4>(u0.w)) * d0.y;                             \
                        const half4 w1a = half4(as_type<char4>(u1.z)) * d1.y;                             \
                        const half4 w1b = half4(as_type<char4>(u1.w)) * d1.y;                             \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;                    \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;                   \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;                    \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;                   \
                        const int kk1 = (p_abs << 6) + 32;                                                \
                        auto mA0 = tX0.slice(kk1, 0);                                                     \
                        op.run(mA0, rw, acc0);                                                            \
                        if constexpr (kR1) {                                                              \
                            auto mA1 = tX1.slice(kk1, 0);                                                 \
                            op.run(mA1, rw, acc1);                                                        \
                        }                                                                                 \
                    }                                                                                     \
                    u0 = u0_n;                                                                            \
                    u1 = u1_n;                                                                            \
                    d0 = d0_n;                                                                            \
                    d1 = d1_n;                                                                            \
                }                                                                                         \
            }                                                                                             \
        }
        if (!is_inj) {
            if (rows1 > 0) {
                GR_B32_DOWN_RUN(true, true)
            } else {
                GR_B32_DOWN_RUN(true, false)
            }
        } else {
            if (rows1 > 0) {
                GR_B32_DOWN_RUN(false, true)
            } else {
                GR_B32_DOWN_RUN(false, false)
            }
        }
#undef GR_B32_DOWN_RUN
    } else {
        for (int p_abs = p_start; p_abs < p_end; ++p_abs) {
            const int sb = p_abs >> 2;
            const uint p = uint(p_abs & 3);
            for (int odd = 0; odd < 2; ++odd) {
                const int blk_in_sb = int(p * 2u) + odd;
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < half_cap; i += 4) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = n0 + int(ix[1]);
                    half4 w0 = half4(0.0h), w1 = half4(0.0h);
                    if (!is_inj || n_col < hc) {
                        device const uint4* tile = reinterpret_cast<device const uint4*>(
                            w_base + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                        const uint q = uint(ix[0]) >> 2u;
                        const uint4 u = tile[4u * p + q];
                        const half d = reinterpret_cast<device const half*>(tile + 16)[blk_in_sb];
                        w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                        w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                    }
                    rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                    const uint16_t j2 = i + half_cap;
                    rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
                }
                const int kk = (p_abs << 6) + (odd << 5);
                auto mA0 = tX0.slice(kk, 0);
                op.run(mA0, rw, acc0);
                if (rows1 > 0) {
                    auto mA1 = tX1.slice(kk, 0);
                    op.run(mA1, rw, acc1);
                }
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red.f[sg], dextents<int32_t, 2>(16, 16));
    const int tid = int(sg) * 32 + int(lane);
    const ulong split_lo_floats = ulong(rows) * ulong(hc_lr);
    const ulong tot_inj_all = ulong(rows) * ulong(hc);

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_inj) {
        if (tid < rows0 * 4) {
            const int r = tid >> 2;
            const int f4 = tid & 3;
            const float4 part4 = (red.f4[0][tid] + red.f4[1][tid]) + (red.f4[2][tid] + red.f4[3][tid]);
            const ulong dst_off =
                ulong(tg.y) * split_lo_floats + ulong(r0 + r) * ulong(hc_lr) + ulong(n0) + ulong(f4) * 4ul;
            *reinterpret_cast<DownPart4Ptr>(down_part + dst_off) = part4;
        }
    } else {
        if (tid < rows0 * hc) {
            const int r = tid / hc;
            const int h = tid - r * hc;
            const int it = r * 16 + h;
            const float part_v = (red.f[0][it] + red.f[1][it]) + (red.f[2][it] + red.f[3][it]);
            const ulong inj_base = 8ul * split_lo_floats + ulong(tg.y) * tot_inj_all;
            down_part[inj_base + ulong(r0 + r) * ulong(hc) + ulong(h)] = part_v;
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_inj) {
            if (tid < rows1 * 4) {
                const int r = tid >> 2;
                const int f4 = tid & 3;
                const float4 part4 = (red.f4[0][tid] + red.f4[1][tid]) + (red.f4[2][tid] + red.f4[3][tid]);
                const ulong dst_off =
                    ulong(tg.y) * split_lo_floats + ulong(r0 + 16 + r) * ulong(hc_lr) + ulong(n0) + ulong(f4) * 4ul;
                *reinterpret_cast<DownPart4Ptr>(down_part + dst_off) = part4;
            }
        } else {
            if (tid < rows1 * hc) {
                const int r = tid / hc;
                const int h = tid - r * hc;
                const int it = r * 16 + h;
                const float part_v = (red.f[0][it] + red.f[1][it]) + (red.f[2][it] + red.f[3][it]);
                const ulong inj_base = 8ul * split_lo_floats + ulong(tg.y) * tot_inj_all;
                down_part[inj_base + ulong(r0 + 16 + r) * ulong(hc) + ulong(h)] = part_v;
            }
        }
    }
    return true;
}

kernel void poly_a10_gr_b32_down_sk8_k8(constant GrB32DownSk8Args& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup GrB32DownRedTgsm red;
    (void) gr_b32_down_sk8_body<device float*, device float4*>(
        a.w_down, a.w_inj, a.xn_h, a.down_part,
        a.row_bytes, a.hc_dim, a.hc_lr, a.hc, a.rows, a.has_inj,
        tg, sg, lane, red);
}

// ---- Kernel 2b: Opt-in SK=8 GR Down + Self-Resetting Last-TG lo_h / out_inj Epilogue ----
// Reuses the exact down_sk8_k8 matmul/partial-write body. The unique 8th arriving TG for each
// (tg.x, tg.z) reduces down_part[0..7] once in balanced order into FP16 lo_h (or FP32 out_inj)
// and resets tile_done[tile_id * 32u] to 0.
// Grid: {hc_lr/16 + has_inj, 8, ceil(rows / 32)}, Threads: 128 (K_SG=4).
kernel void poly_a10_gr_b32_down_sk8_devlo_k8(constant GrB32DownSk8DevloArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    // Host guarantees m_tiles = ceil(rows/32) <= 2 for 64-row scratch (tile_id < 34) and <= 4 for
    // R127 scratch (tile_id < 68).
    if (tg.x >= 17u || tg.z >= 4u || a.rows < 1 || a.rows > 127 ||
        a.hc != 4 || a.hc_lr != 256 || a.hc_dim <= 0 || (a.hc_dim % 2048) != 0) {
        return;
    }
    threadgroup GrB32DownRedTgsm red;
    threadgroup uint s_is_last;
    const bool ran = gr_b32_down_sk8_body<
        coherent(device) device float*, coherent(device) device float4*>(
        a.w_down, a.w_inj, a.xn_h, a.down_part,
        a.row_bytes, a.hc_dim, a.hc_lr, a.hc, a.rows, a.has_inj,
        tg, sg, lane, red);
    if (!ran) return;

    const int tid = int(sg) * 32 + int(lane);
    const uint tile_id = uint(tg.z) * 17u + uint(tg.x);
    const uint tile_slot = tile_id * 32u;  // 128 B Apple Silicon cache-line stride per tile
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        s_is_last = (atomic_fetch_add_explicit(&a.tile_done[tile_slot], 1u, memory_order_relaxed) == 7u)
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);

    const int r0 = int(tg.z) * 32;
    const int rows_t = min(32, a.rows - r0);
    const int hc_lr = a.hc_lr;
    const int hc = a.hc;
    const bool is_inj = (int(tg.x) >= (hc_lr >> 4));
    const ulong split_lo_floats = ulong(a.rows) * ulong(hc_lr);

    if (!is_inj) {
        if (tid < rows_t * 4) {
            const int r = tid >> 2;
            const int f4 = tid & 3;
            const int n0 = int(tg.x) * 16;
            const ulong split_lo_f4 = split_lo_floats >> 2ul;
            const ulong u_f4 = ((ulong(r0 + r) * ulong(hc_lr) + ulong(n0)) >> 2ul) + ulong(f4);
            coherent(device) device const float4* part_lo4 =
                reinterpret_cast<coherent(device) device const float4*>(a.down_part);
            const float4 s0 = (part_lo4[u_f4] + part_lo4[split_lo_f4 + u_f4]) +
                              (part_lo4[2ul * split_lo_f4 + u_f4] + part_lo4[3ul * split_lo_f4 + u_f4]);
            const float4 s1 = (part_lo4[4ul * split_lo_f4 + u_f4] + part_lo4[5ul * split_lo_f4 + u_f4]) +
                              (part_lo4[6ul * split_lo_f4 + u_f4] + part_lo4[7ul * split_lo_f4 + u_f4]);
            const float4 v4 = (s0 + s1) * 0.25f;
            const float4 silu4 = v4 * gr_b32_fast_sig4(v4);
            reinterpret_cast<device half4*>(a.lo_h)[u_f4] =
                half4(clamp(silu4, float4(-65504.0f), float4(65504.0f)));
        }
    } else if (a.out_inj != nullptr) {
        if (tid < rows_t * hc) {
            const ulong tot_inj_all = ulong(a.rows) * ulong(hc);
            coherent(device) device const float* part_inj = a.down_part + 8ul * split_lo_floats;
            const ulong u_off = ulong(r0) * ulong(hc) + ulong(tid);
            const float s0 = (part_inj[u_off] + part_inj[tot_inj_all + u_off]) +
                             (part_inj[2ul * tot_inj_all + u_off] + part_inj[3ul * tot_inj_all + u_off]);
            const float s1 = (part_inj[4ul * tot_inj_all + u_off] + part_inj[5ul * tot_inj_all + u_off]) +
                             (part_inj[6ul * tot_inj_all + u_off] + part_inj[7ul * tot_inj_all + u_off]);
            a.out_inj[u_off] = s0 + s1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        atomic_store_explicit(&a.tile_done[tile_slot], 0u, memory_order_relaxed);
    }
}

// ---- Kernel 3: Prologue-Fused Split-K (SK=8) Reduction + TM=32 GR Up + Gate Mean (+ Inline Inject) ----
// Grid: {ceil(n_embd / 16), ceil(rows / 32), 1}, Threads: 256 (4 streams x K_SG=2).
// TGSM: s_lo (16 KiB) + gate[8][256] (8 KiB) = 24 KiB <= 32 KiB.
kernel void poly_a10_gr_b32_up_reduce_sk8_k8(constant GrB32UpReduceSk8Args& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg.x) * 16;
    const int r0 = int(tg.y) * 32;
    const int rows_rem = a.rows - r0;
    if (c0 >= n_embd || a.hc != 4 || a.hc_lr != 256 || rows_rem <= 0) return;
    const int rows_t = min(32, rows_rem);
    const int rows0 = min(16, rows_t);
    const int rows1 = max(0, rows_t - 16);

    const int hc = a.hc;
    const ulong row_bytes = a.row_bytes;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    threadgroup GrB32UpLoTgsm s_lo;
    threadgroup float gate[8][256];

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo0(
        s_lo.lo, dextents<int32_t, 2>(256, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo1(
        s_lo.lo + 16 * 256, dextents<int32_t, 2>(256, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tLo0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    const uint16_t half_cap = rw.get_capacity() / 2;
    uint q0 = 0u, q1 = 0u;
    bool v0 = false, v1 = false;
    device const uint4* t0 = nullptr;
    device const uint4* t1 = nullptr;
    uint4 u0_0 = uint4(0u), u1_0 = uint4(0u);
    half4 d0_h4 = half4(0.0h), d1_h4 = half4(0.0h);
    const uint p_base = (ks == 0) ? 0u : 2u;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = c0 + int(ix0[1]);
        const int ncol1 = c0 + int(ix1[1]);
        q0 = uint(ix0[0]) >> 2u;
        q1 = uint(ix1[0]) >> 2u;
        v0 = (ncol0 < n_embd);
        v1 = (ncol1 < n_embd);
        t0 = reinterpret_cast<device const uint4*>(v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream);
        t1 = reinterpret_cast<device const uint4*>(v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream);
        if (v0) {
            u0_0 = t0[4u * p_base + q0];
            d0_h4 = reinterpret_cast<device const half4*>(t0 + 16)[ks];
        }
        if (v1) {
            u1_0 = t1[4u * p_base + q1];
            d1_h4 = reinterpret_cast<device const half4*>(t1 + 16)[ks];
        }
    }

    // Inline tg.x == 0 8-way balanced reduction of L2-hot inject partials -> out_inj[r0..r0+rows_t-1].
    if (tg.x == 0u && a.out_inj != nullptr) {
        const int tot_inj_t = rows_t * hc;
        if (tid < tot_inj_t) {
            const ulong tot_inj_all = ulong(a.rows) * ulong(hc);
            device const float* part_inj = a.down_part + 8ul * ulong(a.rows) * 256ul;
            const ulong u_off = ulong(r0) * ulong(hc) + ulong(tid);
            const float s0 = (part_inj[u_off] + part_inj[tot_inj_all + u_off]) +
                             (part_inj[2ul * tot_inj_all + u_off] + part_inj[3ul * tot_inj_all + u_off]);
            const float s1 = (part_inj[4ul * tot_inj_all + u_off] + part_inj[5ul * tot_inj_all + u_off]) +
                             (part_inj[6ul * tot_inj_all + u_off] + part_inj[7ul * tot_inj_all + u_off]);
            a.out_inj[u_off] = s0 + s1;
        }
    }

    // Cooperative 8-way balanced reduction of down_part[0..7][r0..r0+rows_t-1] -> s_lo[32 * 256].
    const ulong split_lo_f4 = ulong(a.rows) * 64ul;
    device const float4* part_lo4 = reinterpret_cast<device const float4*>(a.down_part) + ulong(r0) * 64ul;
    const int valid4 = rows_t * 64;
    for (int idx4 = tid; idx4 < 2048; idx4 += 256) {
        if (idx4 < valid4) {
            const ulong u_idx = ulong(idx4);
            const float4 s0 = (part_lo4[u_idx] + part_lo4[split_lo_f4 + u_idx]) +
                              (part_lo4[2ul * split_lo_f4 + u_idx] + part_lo4[3ul * split_lo_f4 + u_idx]);
            const float4 s1 = (part_lo4[4ul * split_lo_f4 + u_idx] + part_lo4[5ul * split_lo_f4 + u_idx]) +
                              (part_lo4[6ul * split_lo_f4 + u_idx] + part_lo4[7ul * split_lo_f4 + u_idx]);
            const float4 v4 = (s0 + s1) * 0.25f;
            const float4 silu4 = v4 * gr_b32_fast_sig4(v4);
            s_lo.lo4[idx4] = half4(clamp(silu4, float4(-65504.0f), float4(65504.0f)));
        } else {
            s_lo.lo4[idx4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    if (half_cap == 8) {
        uint4 u0_1 = uint4(0u), u1_1 = uint4(0u);
        if (v0) u0_1 = t0[4u * (p_base + 1u) + q0];
        if (v1) u1_1 = t1[4u * (p_base + 1u) + q1];
        const int k_base = ks * 128;

#define GR_B32_UP_STEP(UX, UY, UZ, UW, D0, D1, KOFF)                                   \
        {                                                                              \
            const half4 w0a = half4(as_type<char4>(UX)) * (D0);                        \
            const half4 w0b = half4(as_type<char4>(UY)) * (D0);                        \
            const half4 w1a = half4(as_type<char4>(UZ)) * (D1);                        \
            const half4 w1b = half4(as_type<char4>(UW)) * (D1);                        \
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;             \
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;            \
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;             \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;            \
            auto mA0 = tLo0.slice(k_base + (KOFF), 0);                                 \
            op.run(mA0, rw, acc0);                                                     \
            if (rows1 > 0) {                                                           \
                auto mA1 = tLo1.slice(k_base + (KOFF), 0);                             \
                op.run(mA1, rw, acc1);                                                 \
            }                                                                          \
        }

        GR_B32_UP_STEP(u0_0.x, u0_0.y, u1_0.x, u1_0.y, d0_h4.x, d1_h4.x, 0)
        GR_B32_UP_STEP(u0_0.z, u0_0.w, u1_0.z, u1_0.w, d0_h4.y, d1_h4.y, 32)
        GR_B32_UP_STEP(u0_1.x, u0_1.y, u1_1.x, u1_1.y, d0_h4.z, d1_h4.z, 64)
        GR_B32_UP_STEP(u0_1.z, u0_1.w, u1_1.z, u1_1.w, d0_h4.w, d1_h4.w, 96)
#undef GR_B32_UP_STEP
    } else {
        const int b_start = ks * 4;
        const int b_end = b_start + 4;
        for (int blk = b_start; blk < b_end; ++blk) {
            const uint p = uint(blk & 7) >> 1u;
            const uint odd = uint(blk) & 1u;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = c0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_embd) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_stream + ulong(n_col) * row_bytes);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tLo0.slice(blk << 5, 0);
            op.run(mA0, rw, acc0);
            if (rows1 > 0) {
                auto mA1 = tLo1.slice(blk << 5, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        gate[sg], dextents<int32_t, 2>(16, 16));
    const ulong ne = ulong(n_embd);

    acc0.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows0 * 16) {
        const int t_loc = tid >> 4;
        const int f = tid & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                        gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
            const float4 sig_vec = gr_b32_fast_sig4(g_vec);
            const ulong base = ulong(r0 + t_loc) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                        float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(r0 + t_loc) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows1 * 16) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                            gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
                const float4 sig_vec = gr_b32_fast_sig4(g_vec);
                const ulong base = ulong(r0 + 16 + t_loc) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                            float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r0 + 16 + t_loc) * ne + ulong(col);
                a.out_mixed[out_idx] = mean;
                if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}

// ---- Kernel 3b: Opt-in Device-lo_h TM=32 GR Up + Gate Mean (NT=1, K_SG=2) ----
// Matches Gate 0 winner gr_up_devlo_impl<1, 2, false>: reads FP16 lo_h[rows, 256] directly from
// device memory (0 down_part read, 0 out_inj write, 0 s_lo TGSM).
// Grid: {ceil(n_embd / 16), ceil(rows / 32), 1}, Threads: 256 (4 streams x K_SG=2).
// TGSM: gate[8][256] = 8 KiB <= 32 KiB.
kernel void poly_a10_gr_b32_up_devlo_16_k2_k8(constant GrB32UpDevloArgs& a [[buffer(0)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg.x) * 16;
    const int r0 = int(tg.y) * 32;
    const int rows_rem = a.rows - r0;
    if (c0 >= n_embd || a.hc != 4 || a.hc_lr != 256 || rows_rem <= 0) return;
    const int rows_t = min(32, rows_rem);
    const int rows0 = min(16, rows_t);
    const int rows1 = max(0, rows_t - 16);

    const ulong row_bytes = a.row_bytes;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    threadgroup float gate[8][256];

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo0(
        a.lo_h + ulong(r0) * 256ul, dextents<int32_t, 2>(256, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo1(
        a.lo_h + ulong(r0 + (rows1 > 0 ? 16 : 0)) * 256ul, dextents<int32_t, 2>(256, max(1, rows1)));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tLo0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = c0 + int(ix0[1]);
        const int ncol1 = c0 + int(ix1[1]);
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const bool v0 = (ncol0 < n_embd);
        const bool v1 = (ncol1 < n_embd);
        device const uint4* t0 =
            reinterpret_cast<device const uint4*>(v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream);
        device const uint4* t1 =
            reinterpret_cast<device const uint4*>(v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream);
        const uint p_base = uint(ks) * 2u;
        uint4 u0_0 = uint4(0u), u1_0 = uint4(0u), u0_1 = uint4(0u), u1_1 = uint4(0u);
        half4 d0_h4 = half4(0.0h), d1_h4 = half4(0.0h);
        if (v0) {
            u0_0 = t0[4u * p_base + q0];
            u0_1 = t0[4u * (p_base + 1u) + q0];
            d0_h4 = reinterpret_cast<device const half4*>(t0 + 16)[ks];
        }
        if (v1) {
            u1_0 = t1[4u * p_base + q1];
            u1_1 = t1[4u * (p_base + 1u) + q1];
            d1_h4 = reinterpret_cast<device const half4*>(t1 + 16)[ks];
        }
        const int k_base = ks * 128;

#define GR_B32_DEVLO_UP_STEP(UX, UY, UZ, UW, D0, D1, KOFF)                             \
        {                                                                              \
            const half4 w0a = half4(as_type<char4>(UX)) * (D0);                        \
            const half4 w0b = half4(as_type<char4>(UY)) * (D0);                        \
            const half4 w1a = half4(as_type<char4>(UZ)) * (D1);                        \
            const half4 w1b = half4(as_type<char4>(UW)) * (D1);                        \
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;             \
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;            \
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;             \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;            \
            auto mA0 = tLo0.slice(k_base + (KOFF), 0);                                 \
            op.run(mA0, rw, acc0);                                                     \
            if (rows1 > 0) {                                                           \
                auto mA1 = tLo1.slice(k_base + (KOFF), 0);                             \
                op.run(mA1, rw, acc1);                                                 \
            }                                                                          \
        }

        GR_B32_DEVLO_UP_STEP(u0_0.x, u0_0.y, u1_0.x, u1_0.y, d0_h4.x, d1_h4.x, 0)
        GR_B32_DEVLO_UP_STEP(u0_0.z, u0_0.w, u1_0.z, u1_0.w, d0_h4.y, d1_h4.y, 32)
        GR_B32_DEVLO_UP_STEP(u0_1.x, u0_1.y, u1_1.x, u1_1.y, d0_h4.z, d1_h4.z, 64)
        GR_B32_DEVLO_UP_STEP(u0_1.z, u0_1.w, u1_1.z, u1_1.w, d0_h4.w, d1_h4.w, 96)
#undef GR_B32_DEVLO_UP_STEP
    } else {
        const int b_start = ks * 4;
        const int b_end = b_start + 4;
        for (int blk = b_start; blk < b_end; ++blk) {
            const uint p = uint(blk & 7) >> 1u;
            const uint odd = uint(blk) & 1u;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = c0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_embd) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_stream + ulong(n_col) * row_bytes);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tLo0.slice(blk << 5, 0);
            op.run(mA0, rw, acc0);
            if (rows1 > 0) {
                auto mA1 = tLo1.slice(blk << 5, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        gate[sg], dextents<int32_t, 2>(16, 16));
    const ulong ne = ulong(n_embd);

    acc0.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows0 * 16) {
        const int t_loc = tid >> 4;
        const int f = tid & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                        gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
            const float4 sig_vec = gr_b32_fast_sig4(g_vec);
            const ulong base = ulong(r0 + t_loc) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                        float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(r0 + t_loc) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows1 * 16) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                            gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
                const float4 sig_vec = gr_b32_fast_sig4(g_vec);
                const ulong base = ulong(r0 + 16 + t_loc) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                            float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r0 + 16 + t_loc) * ne + ulong(col);
                a.out_mixed[out_idx] = mean;
                if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}


// ---- Raw Q6_K (hc_lr=256, 1 superblock = 210 B/row) Helpers & GR Up Kernels ----

static inline uint gr_b32_rd32_u16(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

template <int QD>
static inline uint gr_b32_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int QD>
static inline void gr_b32_q6_decode_pair_h(uint qla, uint qlb, uint qha, uint qhb,
                                           half dsa, half dsb,
                                           thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | gr_b32_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | gr_b32_q6_hbit<QD>(qhb);
    wa = half4(as_type<char4>(qa) - char4(32)) * dsa;
    wb = half4(as_type<char4>(qb) - char4(32)) * dsb;
}

static inline half gr_b32_q6_decode_scalar(device const uchar* bl, int k) {
    const int n = k >> 7;
    const int jj = k & 127;
    const int qd = jj >> 5;
    const int l = jj & 31;
    const uchar ql_b = bl[64 * n + l + ((qd & 1) ? 32 : 0)];
    const uchar qh_b = bl[128 + 32 * n + l];
    const char sc_b = reinterpret_cast<device const char*>(bl + 192 + 8 * n)[2 * qd + ((l >= 16) ? 1 : 0)];
    const float d_f = float(*reinterpret_cast<device const half*>(bl + 208));
    const uint lo4 = (qd >= 2) ? (uint(ql_b) >> 4u) : (uint(ql_b) & 0xFu);
    const uint hi2 = (uint(qh_b) >> uint(2 * qd)) & 3u;
    const int q6 = int(lo4 | (hi2 << 4u)) - 32;
    const half ds = half(clamp(d_f * float(sc_b), -65504.0f, 65504.0f));
    return half(q6) * ds;
}

template <typename LoTensorT, typename OpT, typename RwT, typename AccT>
static inline void gr_b32_up_q6_k_matmul(device const uchar* w_stream,
                                         ulong row_bytes,
                                         int n_embd, int c0, int ks, int rows1,
                                         thread LoTensorT& tLo0,
                                         thread LoTensorT& tLo1,
                                         thread OpT& op,
                                         thread RwT& rw,
                                         thread AccT& acc0,
                                         thread AccT& acc1) {
    const uint16_t cap = rw.get_capacity();
    bool my_k4 = (cap == 16);
    if (my_k4) {
        const auto i0  = rw.get_multidimensional_index(uint16_t(0));
        const auto i4  = rw.get_multidimensional_index(uint16_t(4));
        const auto i8  = rw.get_multidimensional_index(uint16_t(8));
        const auto i12 = rw.get_multidimensional_index(uint16_t(12));
        my_k4 = ((i0[0] & 3) == 0) && (i0[0] >= 0 && i0[0] < 16) &&
                ((i4[0] & 3) == 0) && (i4[0] >= 0 && i4[0] < 16) &&
                (i8[0] == i0[0] + 16) && (i8[1] == i0[1]) &&
                (i12[0] == i4[0] + 16) && (i12[1] == i4[1]);
        for (uint16_t b = 0; b < 16 && my_k4; b += 4) {
            const auto ib = rw.get_multidimensional_index(b);
            for (uint16_t d = 1; d < 4; ++d) {
                const auto id = rw.get_multidimensional_index(uint16_t(b + d));
                if (id[0] != ib[0] + int(d) || id[1] != ib[1]) my_k4 = false;
            }
        }
    }
    if (simd_all(my_k4)) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = c0 + int(ix0[1]);
        const int ncol1 = c0 + int(ix1[1]);
        const uint l0 = uint(ix0[0]);
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < n_embd);
        const bool v1 = (ncol1 < n_embd);
        device const uchar* bl0 = v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream;
        device const uchar* bl1 = v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream;
        const float d0 = v0 ? float(*reinterpret_cast<device const half*>(bl0 + 208u)) : 0.0f;
        const float d1 = v1 ? float(*reinterpret_cast<device const half*>(bl1 + 208u)) : 0.0f;
        uint h0a = 0u, h0b = 0u, s0_lo = 0u, s0_hi = 0u;
        uint h1a = 0u, h1b = 0u, s1_lo = 0u, s1_hi = 0u;
        if (v0) {
            device const uchar* qh0 = bl0 + 128u + 32u * uint(ks) + l0;
            h0a   = gr_b32_rd32_u16(qh0);
            h0b   = gr_b32_rd32_u16(qh0 + 16u);
            s0_lo = gr_b32_rd32_u16(bl0 + 192u + 8u * uint(ks));
            s0_hi = gr_b32_rd32_u16(bl0 + 196u + 8u * uint(ks));
        }
        if (v1) {
            device const uchar* qh1 = bl1 + 128u + 32u * uint(ks) + l1;
            h1a   = gr_b32_rd32_u16(qh1);
            h1b   = gr_b32_rd32_u16(qh1 + 16u);
            s1_lo = gr_b32_rd32_u16(bl1 + 192u + 8u * uint(ks));
            s1_hi = gr_b32_rd32_u16(bl1 + 196u + 8u * uint(ks));
        }
        const half4 ds0_lo = half4(clamp(float4(as_type<char4>(s0_lo)) * d0, -65504.0f, 65504.0f));
        const half4 ds0_hi = half4(clamp(float4(as_type<char4>(s0_hi)) * d0, -65504.0f, 65504.0f));
        const half4 ds1_lo = half4(clamp(float4(as_type<char4>(s1_lo)) * d1, -65504.0f, 65504.0f));
        const half4 ds1_hi = half4(clamp(float4(as_type<char4>(s1_hi)) * d1, -65504.0f, 65504.0f));
        const int k_base = ks * 128;
        device const uchar* ql0 = bl0 + 64u * uint(ks) + l0;
        device const uchar* ql1 = bl1 + 64u * uint(ks) + l1;

#define GR_B32_Q6_STEP(QD, L0A, L0B, L1A, L1B, DS0A, DS0B, DS1A, DS1B, KOFF)             \
        {                                                                                \
            half4 w0a, w0b, w1a, w1b;                                                    \
            gr_b32_q6_decode_pair_h<QD>(L0A, L0B, h0a, h0b, DS0A, DS0B, w0a, w0b);       \
            gr_b32_q6_decode_pair_h<QD>(L1A, L1B, h1a, h1b, DS1A, DS1B, w1a, w1b);       \
            rw[0]  = w0a.x; rw[1]  = w0a.y; rw[2]  = w0a.z; rw[3]  = w0a.w;              \
            rw[8]  = w0b.x; rw[9]  = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;              \
            rw[4]  = w1a.x; rw[5]  = w1a.y; rw[6]  = w1a.z; rw[7]  = w1a.w;              \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;              \
            auto mA0 = tLo0.slice(k_base + (KOFF), 0);                                   \
            op.run(mA0, rw, acc0);                                                       \
            if (rows1 > 0) {                                                             \
                auto mA1 = tLo1.slice(k_base + (KOFF), 0);                               \
                op.run(mA1, rw, acc1);                                                   \
            }                                                                            \
        }

        {
            const uint l0a = v0 ? gr_b32_rd32_u16(ql0)       : 0u;
            const uint l0b = v0 ? gr_b32_rd32_u16(ql0 + 16u) : 0u;
            const uint l1a = v1 ? gr_b32_rd32_u16(ql1)       : 0u;
            const uint l1b = v1 ? gr_b32_rd32_u16(ql1 + 16u) : 0u;
            GR_B32_Q6_STEP(0, l0a, l0b, l1a, l1b, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, 0)
            GR_B32_Q6_STEP(2, l0a, l0b, l1a, l1b, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, 64)
        }
        {
            const uint l0a = v0 ? gr_b32_rd32_u16(ql0 + 32u) : 0u;
            const uint l0b = v0 ? gr_b32_rd32_u16(ql0 + 48u) : 0u;
            const uint l1a = v1 ? gr_b32_rd32_u16(ql1 + 32u) : 0u;
            const uint l1b = v1 ? gr_b32_rd32_u16(ql1 + 48u) : 0u;
            GR_B32_Q6_STEP(1, l0a, l0b, l1a, l1b, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, 32)
            GR_B32_Q6_STEP(3, l0a, l0b, l1a, l1b, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, 96)
        }
#undef GR_B32_Q6_STEP
    } else {
        const int b_start = ks * 4;
        const int b_end = b_start + 4;
        for (int blk = b_start; blk < b_end; ++blk) {
            for (uint16_t i = 0; i < cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = c0 + int(ix[1]);
                    rw[i] = (n_col < n_embd)
                                ? gr_b32_q6_decode_scalar(w_stream + ulong(n_col) * row_bytes,
                                                          (blk << 5) + int(ix[0]))
                                : 0.0h;
                }
            }
            auto mA0 = tLo0.slice(blk << 5, 0);
            op.run(mA0, rw, acc0);
            if (rows1 > 0) {
                auto mA1 = tLo1.slice(blk << 5, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }
}

// ---- Kernel 3c: Stock SK=8 Reduction + TM=32 Raw Q6_K GR Up + Gate Mean (+ Inline Inject) ----
// Grid: {ceil(n_embd / 16), ceil(rows / 32), 1}, Threads: 256 (4 streams x K_SG=2).
// TGSM: s_lo (16 KiB) + gate[8][256] (8 KiB) = 24 KiB <= 32 KiB.
kernel void poly_a10_gr_b32_up_reduce_sk8_q6_K(constant GrB32UpReduceSk8Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               ushort sg [[simdgroup_index_in_threadgroup]],
                                               ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg.x) * 16;
    const int r0 = int(tg.y) * 32;
    const int rows_rem = a.rows - r0;
    if (c0 >= n_embd || a.hc != 4 || a.hc_lr != 256 || rows_rem <= 0) return;
    const int rows_t = min(32, rows_rem);
    const int rows0 = min(16, rows_t);
    const int rows1 = max(0, rows_t - 16);

    const int hc = a.hc;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    threadgroup GrB32UpLoTgsm s_lo;
    threadgroup float gate[8][256];

    if (tg.x == 0u && a.out_inj != nullptr) {
        const int tot_inj_t = rows_t * hc;
        if (tid < tot_inj_t) {
            const ulong tot_inj_all = ulong(a.rows) * ulong(hc);
            device const float* part_inj = a.down_part + 8ul * ulong(a.rows) * 256ul;
            const ulong u_off = ulong(r0) * ulong(hc) + ulong(tid);
            const float s0 = (part_inj[u_off] + part_inj[tot_inj_all + u_off]) +
                             (part_inj[2ul * tot_inj_all + u_off] + part_inj[3ul * tot_inj_all + u_off]);
            const float s1 = (part_inj[4ul * tot_inj_all + u_off] + part_inj[5ul * tot_inj_all + u_off]) +
                             (part_inj[6ul * tot_inj_all + u_off] + part_inj[7ul * tot_inj_all + u_off]);
            a.out_inj[u_off] = s0 + s1;
        }
    }

    const ulong split_lo_f4 = ulong(a.rows) * 64ul;
    device const float4* part_lo4 = reinterpret_cast<device const float4*>(a.down_part) + ulong(r0) * 64ul;
    const int valid4 = rows_t * 64;
    for (int idx4 = tid; idx4 < 2048; idx4 += 256) {
        if (idx4 < valid4) {
            const ulong u_idx = ulong(idx4);
            const float4 s0 = (part_lo4[u_idx] + part_lo4[split_lo_f4 + u_idx]) +
                              (part_lo4[2ul * split_lo_f4 + u_idx] + part_lo4[3ul * split_lo_f4 + u_idx]);
            const float4 s1 = (part_lo4[4ul * split_lo_f4 + u_idx] + part_lo4[5ul * split_lo_f4 + u_idx]) +
                              (part_lo4[6ul * split_lo_f4 + u_idx] + part_lo4[7ul * split_lo_f4 + u_idx]);
            const float4 v4 = (s0 + s1) * 0.25f;
            const float4 silu4 = v4 * gr_b32_fast_sig4(v4);
            s_lo.lo4[idx4] = half4(clamp(silu4, float4(-65504.0f), float4(65504.0f)));
        } else {
            s_lo.lo4[idx4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo0(
        s_lo.lo, dextents<int32_t, 2>(256, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo1(
        s_lo.lo + 16 * 256, dextents<int32_t, 2>(256, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tLo0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * a.row_bytes;
    gr_b32_up_q6_k_matmul(w_stream, a.row_bytes, n_embd, c0, ks, rows1, tLo0, tLo1, op, rw, acc0, acc1);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        gate[sg], dextents<int32_t, 2>(16, 16));
    const ulong ne = ulong(n_embd);

    acc0.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows0 * 16) {
        const int t_loc = tid >> 4;
        const int f = tid & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                        gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
            const float4 sig_vec = gr_b32_fast_sig4(g_vec);
            const ulong base = ulong(r0 + t_loc) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                        float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(r0 + t_loc) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows1 * 16) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                            gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
                const float4 sig_vec = gr_b32_fast_sig4(g_vec);
                const ulong base = ulong(r0 + 16 + t_loc) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                            float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r0 + 16 + t_loc) * ne + ulong(col);
                a.out_mixed[out_idx] = mean;
                if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}

// ---- Kernel 3d: Device-lo_h TM=32 Raw Q6_K GR Up + Gate Mean (NT=1, K_SG=2) ----
// Grid: {ceil(n_embd / 16), ceil(rows / 32), 1}, Threads: 256 (4 streams x K_SG=2).
// TGSM: gate[8][256] = 8 KiB <= 32 KiB.
kernel void poly_a10_gr_b32_up_devlo_16_k2_q6_K(constant GrB32UpDevloArgs& a [[buffer(0)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg.x) * 16;
    const int r0 = int(tg.y) * 32;
    const int rows_rem = a.rows - r0;
    if (c0 >= n_embd || a.hc != 4 || a.hc_lr != 256 || rows_rem <= 0) return;
    const int rows_t = min(32, rows_rem);
    const int rows0 = min(16, rows_t);
    const int rows1 = max(0, rows_t - 16);

    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    threadgroup float gate[8][256];

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo0(
        a.lo_h + ulong(r0) * 256ul, dextents<int32_t, 2>(256, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo1(
        a.lo_h + ulong(r0 + (rows1 > 0 ? 16 : 0)) * 256ul, dextents<int32_t, 2>(256, max(1, rows1)));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tLo0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * a.row_bytes;
    gr_b32_up_q6_k_matmul(w_stream, a.row_bytes, n_embd, c0, ks, rows1, tLo0, tLo1, op, rw, acc0, acc1);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        gate[sg], dextents<int32_t, 2>(16, 16));
    const ulong ne = ulong(n_embd);

    acc0.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows0 * 16) {
        const int t_loc = tid >> 4;
        const int f = tid & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                        gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
            const float4 sig_vec = gr_b32_fast_sig4(g_vec);
            const ulong base = ulong(r0 + t_loc) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                        float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(r0 + t_loc) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows1 * 16) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(gate[0][tid] + gate[1][tid], gate[2][tid] + gate[3][tid],
                                            gate[4][tid] + gate[5][tid], gate[6][tid] + gate[7][tid]);
                const float4 sig_vec = gr_b32_fast_sig4(g_vec);
                const ulong base = ulong(r0 + 16 + t_loc) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(float(a.xn_h[base]), float(a.xn_h[base + ne]),
                                            float(a.xn_h[base + 2ul * ne]), float(a.xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r0 + 16 + t_loc) * ne + ulong(col);
                a.out_mixed[out_idx] = mean;
                if (a.out_xh != nullptr) a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}
