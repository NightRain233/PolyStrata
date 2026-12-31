// metal/src/poly/direct_i8_a10.metal - Apple10 zero-copy direct-INT8 prefill producer kernels:
//   1) poly_a10_mul_sigmoid_to_i8_row: QSA `att * sigmoid(qg_gate)` -> (x_i8, xs) directly in DqStore
//      (eliminates FP32 `att_` write + read + standalone `poly_f32_to_i8_row`).
//   2) poly_a10_swiglu_clamp_to_i8_row: ShExp `silu(min(g, lim)) * clamp(u, -lim, lim)` -> (x_i8, xs)
//      directly in DqStore (0 TGSM, 0 barriers for cols <= 512; eliminates FP16 `mqx_` + `poly_half_to_i8_row`).
// Compiled with fast_math=false for exact NaN/Inf sanitization and IEEE-accurate exp/rint.
#include <metal_stdlib>
using namespace metal;

struct DirectI8MulSigArgs {
    device void* p[4]; // 0:att (f32), 1:qg_gate (f32, qg + head_dim), 2:dst_i8, 3:dst_s
    uint rows;
    uint cols;         // n_head * head_dim (% 16 == 0)
    uint head_dim;     // % 16 == 0
    uint pad0;
};
static_assert(sizeof(DirectI8MulSigArgs) == 48, "DirectI8MulSigArgs size mismatch");

struct DirectI8SwigluArgs {
    device void* p[4]; // 0:g (f32), 1:u (f32), 2:dst_i8, 3:dst_s
    uint rows;
    uint cols;         // n_ff (% 16 == 0)
    float limit;
    uint pad0;
};
static_assert(sizeof(DirectI8SwigluArgs) == 48, "DirectI8SwigluArgs size mismatch");

// QSA fused mul_sigmoid + per-row INT8 quantization.
// Grid: {rows, 1, 1}, Threads: 32 (cols<=512), 64 (<=1024), 128 (<=2048), 256 (>2048).
// 1-pass in registers for cols <= 4096 (16 scalar regs/thread, 1 TG barrier, 32 B TGSM).
kernel void poly_a10_mul_sigmoid_to_i8_row(constant DirectI8MulSigArgs& a [[buffer(0)]],
                                           uint row [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort nsg [[simdgroups_per_threadgroup]]) {
    if (row >= a.rows) return;
    threadgroup float s_max[8];
    const ulong cols = ulong(a.cols);
    const uint hd = a.head_dim;
    const uint hd2 = hd * 2u;
    device const float* att_row = static_cast<device const float*>(a.p[0]) + ulong(row) * cols;
    device const float* qg_row  = static_cast<device const float*>(a.p[1]) + ulong(row) * (cols * 2ul);
    device int8_t* dst_row      = static_cast<device int8_t*>(a.p[2]) + ulong(row) * cols;
    device float*  dst_s        = static_cast<device float*>(a.p[3]);

    const uint ntg = uint(nsg) * 32u;
    const uint stride = ntg * 16u;

    if (a.cols <= stride) {
        const uint k0 = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.cols) {
            const uint h = k0 / hd;
            const uint d = k0 - h * hd;
            device const float4* ap = reinterpret_cast<device const float4*>(att_row + k0);
            device const float4* gp = reinterpret_cast<device const float4*>(qg_row + ulong(h) * ulong(hd2) + ulong(d));
            f0 = ap[0] / (1.0f + exp(-gp[0]));
            f1 = ap[1] / (1.0f + exp(-gp[1]));
            f2 = ap[2] / (1.0f + exp(-gp[2]));
            f3 = ap[3] / (1.0f + exp(-gp[3]));
            f0 = select(float4(0.0f), f0, isfinite(f0));
            f1 = select(float4(0.0f), f1, isfinite(f1));
            f2 = select(float4(0.0f), f2, isfinite(f2));
            f3 = select(float4(0.0f), f3, isfinite(f3));
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        float row_max = amax;
        if (nsg > 1u) {
            if (lane == 0u) s_max[sg] = amax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            row_max = s_max[0];
            for (uint s = 1u; s < uint(nsg); ++s) row_max = max(row_max, s_max[s]);
        }
        if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < a.cols) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += stride) {
        const uint h = k / hd;
        const uint d = k - h * hd;
        device const float4* ap = reinterpret_cast<device const float4*>(att_row + k);
        device const float4* gp = reinterpret_cast<device const float4*>(qg_row + ulong(h) * ulong(hd2) + ulong(d));
        const float4 r0 = ap[0] / (1.0f + exp(-gp[0]));
        const float4 r1 = ap[1] / (1.0f + exp(-gp[1]));
        const float4 r2 = ap[2] / (1.0f + exp(-gp[2]));
        const float4 r3 = ap[3] / (1.0f + exp(-gp[3]));
        const float4 f0 = select(float4(0.0f), r0, isfinite(r0));
        const float4 f1 = select(float4(0.0f), r1, isfinite(r1));
        const float4 f2 = select(float4(0.0f), r2, isfinite(r2));
        const float4 f3 = select(float4(0.0f), r3, isfinite(r3));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < uint(nsg); ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += stride) {
        const uint h = k / hd;
        const uint d = k - h * hd;
        device const float4* ap = reinterpret_cast<device const float4*>(att_row + k);
        device const float4* gp = reinterpret_cast<device const float4*>(qg_row + ulong(h) * ulong(hd2) + ulong(d));
        const float4 r0 = ap[0] / (1.0f + exp(-gp[0]));
        const float4 r1 = ap[1] / (1.0f + exp(-gp[1]));
        const float4 r2 = ap[2] / (1.0f + exp(-gp[2]));
        const float4 r3 = ap[3] / (1.0f + exp(-gp[3]));
        const float4 f0 = select(float4(0.0f), r0, isfinite(r0));
        const float4 f1 = select(float4(0.0f), r1, isfinite(r1));
        const float4 f2 = select(float4(0.0f), r2, isfinite(r2));
        const float4 f3 = select(float4(0.0f), r3, isfinite(r3));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

inline float4 swiglu_clamp_v4(float4 g, float4 u, float limit, bool do_clamp) {
    const bool4 ok = isfinite(g) && isfinite(u);
    if (do_clamp) {
        g = min(g, float4(limit));
        u = clamp(u, float4(-limit), float4(limit));
    }
    const float4 res = (g / (1.0f + exp(-g))) * u;
    return select(float4(0.0f), res, ok && isfinite(res));
}

// ShExp fused SwiGLU (+ optional clamp) + per-row INT8 quantization.
// Fast path cols <= 512: 1 SG (32 lanes) per row, 8 rows/TG (grid {(rows+7)/8, 1, 1}, 256 th/TG),
//                        0 TGSM, 0 threadgroup barriers!
// Generic path cols > 512: grid {rows, 1, 1}, 128 th/TG (cols<=2048) or 256 th/TG (cols>2048).
kernel void poly_a10_swiglu_clamp_to_i8_row(constant DirectI8SwigluArgs& a [[buffer(0)]],
                                            uint tg_x [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]],
                                            ushort nsg [[simdgroups_per_threadgroup]]) {
    const bool do_clamp = isfinite(a.limit) && a.limit > 0.0f;
    const ulong cols = ulong(a.cols);
    device float* dst_s = static_cast<device float*>(a.p[3]);

    if (a.cols <= 512u) {
        const uint row = tg_x * 8u + uint(sg);
        if (row >= a.rows) return;
        const uint k0 = uint(lane) * 16u;
        device const float* g_row = static_cast<device const float*>(a.p[0]) + ulong(row) * cols;
        device const float* u_row = static_cast<device const float*>(a.p[1]) + ulong(row) * cols;
        device int8_t* dst_row    = static_cast<device int8_t*>(a.p[2]) + ulong(row) * cols;

        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.cols) {
            device const float4* gp = reinterpret_cast<device const float4*>(g_row + k0);
            device const float4* up = reinterpret_cast<device const float4*>(u_row + k0);
            f0 = swiglu_clamp_v4(gp[0], up[0], a.limit, do_clamp);
            f1 = swiglu_clamp_v4(gp[1], up[1], a.limit, do_clamp);
            f2 = swiglu_clamp_v4(gp[2], up[2], a.limit, do_clamp);
            f3 = swiglu_clamp_v4(gp[3], up[3], a.limit, do_clamp);
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) dst_s[row] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < a.cols) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    const uint row = tg_x;
    if (row >= a.rows) return;
    threadgroup float s_max[8];
    device const float* g_row = static_cast<device const float*>(a.p[0]) + ulong(row) * cols;
    device const float* u_row = static_cast<device const float*>(a.p[1]) + ulong(row) * cols;
    device int8_t* dst_row    = static_cast<device int8_t*>(a.p[2]) + ulong(row) * cols;
    const uint ntg = uint(nsg) * 32u;
    const uint stride = ntg * 16u;

    if (a.cols <= stride) {
        const uint k0 = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.cols) {
            device const float4* gp = reinterpret_cast<device const float4*>(g_row + k0);
            device const float4* up = reinterpret_cast<device const float4*>(u_row + k0);
            f0 = swiglu_clamp_v4(gp[0], up[0], a.limit, do_clamp);
            f1 = swiglu_clamp_v4(gp[1], up[1], a.limit, do_clamp);
            f2 = swiglu_clamp_v4(gp[2], up[2], a.limit, do_clamp);
            f3 = swiglu_clamp_v4(gp[3], up[3], a.limit, do_clamp);
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_max[0];
        for (uint s = 1u; s < uint(nsg); ++s) row_max = max(row_max, s_max[s]);
        if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < a.cols) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += stride) {
        device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
        device const float4* up = reinterpret_cast<device const float4*>(u_row + k);
        const float4 f0 = swiglu_clamp_v4(gp[0], up[0], a.limit, do_clamp);
        const float4 f1 = swiglu_clamp_v4(gp[1], up[1], a.limit, do_clamp);
        const float4 f2 = swiglu_clamp_v4(gp[2], up[2], a.limit, do_clamp);
        const float4 f3 = swiglu_clamp_v4(gp[3], up[3], a.limit, do_clamp);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < uint(nsg); ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += stride) {
        device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
        device const float4* up = reinterpret_cast<device const float4*>(u_row + k);
        const float4 f0 = swiglu_clamp_v4(gp[0], up[0], a.limit, do_clamp);
        const float4 f1 = swiglu_clamp_v4(gp[1], up[1], a.limit, do_clamp);
        const float4 f2 = swiglu_clamp_v4(gp[2], up[2], a.limit, do_clamp);
        const float4 f3 = swiglu_clamp_v4(gp[3], up[3], a.limit, do_clamp);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}
