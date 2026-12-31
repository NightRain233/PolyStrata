// metal/src/poly/bf16_small_n_a10.metal - High-occupancy 1-row/TG K_SG=4 SIMT BF16 x FP16 -> FP32.
// Grid: {no0 + no1, 1, 1}, Threads: 128 (4 simdgroups cooperating across K in coalesced ushort4 bursts).
// Eliminates 8-TG under-occupancy on 64-core Apple10 for narrow BF16 projections (no <= 512, rows <= 8).
// Compiled with fast_math=false for strict IEEE-754 BF16->FP32 bit-shift conversion and NaN/Inf fidelity.
#include <metal_stdlib>
using namespace metal;

struct A10Bf16SmallNArgs {
    device const ushort* w0;
    device const ushort* w1;
    device const half* x_h;
    device float* y0;
    device float* y1;
    int ni;
    int no0;
    int no1;
    int rows;
    int pad0;
};
static_assert(sizeof(A10Bf16SmallNArgs) == 64, "A10Bf16SmallNArgs ABI");

template <int R>
kernel void poly_a10_bf16_small_n_f16_t(constant A10Bf16SmallNArgs& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const int g = int(tg.x);
    const bool is_second = (g >= a.no0);
    const int o = is_second ? (g - a.no0) : g;
    const int no = is_second ? a.no1 : a.no0;
    if (o >= no) return;

    device const ushort* w_base = is_second ? a.w1 : a.w0;
    device float* y_base = is_second ? a.y1 : a.y0;
    const int n4 = a.ni >> 2;
    device const packed_ushort4* w4 =
        reinterpret_cast<device const packed_ushort4*>(w_base + ulong(o) * ulong(a.ni));
    device const half4* x4 = reinterpret_cast<device const half4*>(a.x_h);

    float acc[R];
#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;

    for (int k = int(tid); k < n4; k += 128) {
        const ushort4 wu = ushort4(w4[k]);
        const float4 wf = as_type<float4>(uint4(wu) << 16u);
#pragma clang loop unroll(full)
        for (int t = 0; t < R; ++t) {
            if (t >= a.rows) break;
            const float4 xf = float4(x4[ulong(t) * ulong(n4) + ulong(k)]);
            acc[t] += dot(wf, xf);
        }
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float red[4][R];
#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) {
        if (t >= a.rows) break;
        const float s = simd_sum(acc[t]);
        if (lane == 0u) red[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < a.rows) {
        const float tot = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
        y_base[ulong(tid) * ulong(no) + ulong(o)] = tot;
    }
}

template [[host_name("poly_a10_bf16_small_n_f16_r1")]]
kernel decltype(poly_a10_bf16_small_n_f16_t<1>) poly_a10_bf16_small_n_f16_t<1>;
template [[host_name("poly_a10_bf16_small_n_f16_r2")]]
kernel decltype(poly_a10_bf16_small_n_f16_t<2>) poly_a10_bf16_small_n_f16_t<2>;
template [[host_name("poly_a10_bf16_small_n_f16_r4")]]
kernel decltype(poly_a10_bf16_small_n_f16_t<4>) poly_a10_bf16_small_n_f16_t<4>;
template [[host_name("poly_a10_bf16_small_n_f16_r8")]]
kernel decltype(poly_a10_bf16_small_n_f16_t<8>) poly_a10_bf16_small_n_f16_t<8>;
