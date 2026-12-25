// metal/src/poly/gemm_swizzle.metal - Opt-in Apple10 Metal 4 MPP dense GEMM kernels
// with 2D Swizzle-M (GROUP_M=8) tile traversal and 64x64_sg2 / 128x64_sg4 tiles.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

static inline int2 swiz_tile_m(uint2 tg, int gm, int gn, int G) {
    if (G <= 1 || gm <= 1 || gn <= 1) return int2(int(tg.x), int(tg.y));
    const int idx = int(tg.y) * gn + int(tg.x);
    const int per_grp = G * gn;
    const int grp = idx / per_grp;
    const int m0 = grp * G;
    const int cur_g = min(G, gm - m0);
    const int in_grp = idx - grp * per_grp;
    const int tn = in_grp / cur_g;
    const int tm = m0 + (in_grp % cur_g);
    return int2(tn, tm);
}

struct GemmSwizArgs {
    device void* p[3];
    int m, n, k, group_m;
};

template<typename TA, typename TB, int TM, int TN, int SG>
kernel void poly_gemm_swiz(constant GemmSwizArgs& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]]) {
    const int gn = (a.n + TN - 1) / TN;
    const int gm = (a.m + TM - 1) / TM;
    if (int(tg.x) >= gn || int(tg.y) >= gm) return;
    const int2 tile = swiz_tile_m(tg.xy, gm, gn, a.group_m);
    const int r0 = tile.y * TM;
    const int f0 = tile.x * TN;
    if (r0 >= a.m || f0 >= a.n) return;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device TA*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device TB, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device TB*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(
        static_cast<device float*>(a.p[2]), dextents<int32_t, 2>(a.n, a.m));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto mY = tY.slice(f0, r0);
    op.run(mA, mB, mY);
}

#define GEMM_SWIZ(TA, TB, TM, TN, SG) \
    template [[host_name("poly_gemm_swiz_" #TA "_" #TB "_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_swiz<TA, TB, TM, TN, SG>) poly_gemm_swiz<TA, TB, TM, TN, SG>;

GEMM_SWIZ(half, half, 64, 64, 2)
GEMM_SWIZ(half, half, 128, 64, 4)
GEMM_SWIZ(half, bfloat, 64, 64, 2)
GEMM_SWIZ(half, bfloat, 128, 64, 4)
GEMM_SWIZ(bfloat, bfloat, 64, 64, 2)
GEMM_SWIZ(bfloat, bfloat, 128, 64, 4)

struct GemmI8SwizArgs {
    device void* p[5];
    int m, n, k, group_m;
};

template<int TM, int TN, int SG>
kernel void poly_gemm_i8_row_swiz(constant GemmI8SwizArgs& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]]) {
    const int gn = (a.n + TN - 1) / TN;
    const int gm = (a.m + TM - 1) / TM;
    if (int(tg.x) >= gn || int(tg.y) >= gm) return;
    const int2 tile = swiz_tile_m(tg.xy, gm, gn, a.group_m);
    const int r0 = tile.y * TM;
    const int f0 = tile.x * TN;
    if (r0 >= a.m || f0 >= a.n) return;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);
    device const float* As = static_cast<device const float*>(a.p[2]);
    device const float* Bs = static_cast<device const float*>(a.p[3]);
    device float* C = static_cast<device float*>(a.p[4]);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int r = r0 + int(ix[1]);
            const int f = f0 + int(ix[0]);
            if (r < a.m && f < a.n) C[ulong(r) * ulong(a.n) + ulong(f)] = float(ci[i]) * (As[r] * Bs[f]);
        }
    }
}

template [[host_name("poly_gemm_i8_row_swiz_64_64_2")]]
kernel decltype(poly_gemm_i8_row_swiz<64, 64, 2>) poly_gemm_i8_row_swiz<64, 64, 2>;
template [[host_name("poly_gemm_i8_row_swiz_128_64_4")]]
kernel decltype(poly_gemm_i8_row_swiz<128, 64, 4>) poly_gemm_i8_row_swiz<128, 64, 4>;
