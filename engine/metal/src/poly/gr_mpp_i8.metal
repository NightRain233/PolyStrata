// metal/src/poly/gr_mpp_i8.metal - Apple10 Metal 4 prefill Gated Residual kernels:
//   - poly_a10_gr_{write_}norm_half_4s{_xn}: 1-TG-per-row 4-stream register-resident RMSNorm (+optional write) -> FP16 mqx_
//   - poly_a10_gr_{write_}norm_half_4s_i8{_xn}: dual-output RMSNorm -> FP16 mqx_ + row-INT8 (X_i8, Xs) in DqStore
//   - poly_a10_gr_{split_}silu_h / _i8_k256: (split +) scaled SiLU -> FP16 or K=256 INT8 (reusing gr_lo_ / gr_lo_inj_)
//   - poly_a10_dequant_q8_0{_k8}_to_{half,i8_k256}: Q8_0 / TileQ8_0_K8 w_up -> FP16 or K=256 INT8 (reusing gr_gate_)
//   - poly_a10_gr_up_gate_mean_mpp_{f16,i8,i8_v2}: fused 4-stream Metal 4 MPP up-projection + sigmoid + mqx_ gate-mean -> out_mixed
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kGrHalfMax = 65504.0f;

struct GrMppNorm4sArgs {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device float* xn_out;
    device half* mq_out;
    device float* inv_out;
    int n_embd;
    int rows;
    float eps;
    uint pad;
};
static_assert(sizeof(GrMppNorm4sArgs) == 72, "GrMppNorm4sArgs size mismatch");

struct GrMppSiluArgs {
    device const float* src;
    device half* lo_h;
    device float* out_inj;
    int hc_lr;
    int hc;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppSiluArgs) == 40, "GrMppSiluArgs size mismatch");

struct GrMppDqArgs {
    device const uchar* w_q8;
    device half* dst_h;
    ulong row_bytes;
    int no;
    int ni;
};
static_assert(sizeof(GrMppDqArgs) == 32, "GrMppDqArgs size mismatch");

struct GrMppUpArgs {
    device half* lo_h;
    device half* w_up_h;
    device const half* xn_h;
    device float* out_mixed;
    int n_embd;
    int hc_lr;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppUpArgs) == 48, "GrMppUpArgs size mismatch");

struct GrMppNorm4sI8Args {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device float* xn_out;
    device half* mq_out;
    device float* inv_out;
    device int8_t* x_i8_out;
    device float* xs_out;
    device const uchar* w_down_inj;
    device float* out_inj;
    ulong w_inj_byte_off;
    ulong w_inj_row_bytes;
    device const half* ye_h;
    device const int* moe_pos;
    device const float* moe_wts;
    device const float* sh_sg;
    int n_embd;
    int rows;
    float eps;
    uint w_inj_is_k8;
    uint moe_topk;
    uint pad;
};
static_assert(sizeof(GrMppNorm4sI8Args) == 160, "GrMppNorm4sI8Args size mismatch");

struct GrShexpGateSigArgs {
    device const float* w_gate;
    device const float* xn;
    device float* sg_out;
    int n_embd;
    int rows;
};
static_assert(sizeof(GrShexpGateSigArgs) == 32, "GrShexpGateSigArgs size mismatch");

struct GrMoeCombineFlushArgs {
    device const half* ye_h;
    device const int* pos;
    device const float* wts;
    device const float* sg;
    device float* fo;
    uint n_tok;
    uint n_embd;
    uint topk;
    uint pad;
};
static_assert(sizeof(GrMoeCombineFlushArgs) == 56, "GrMoeCombineFlushArgs size mismatch");

struct GrMppSiluI8Args {
    device const float* src;
    device int8_t* lo_i8;
    device float* lo_s;
    device float* out_inj;
    int hc_lr;
    int hc;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppSiluI8Args) == 48, "GrMppSiluI8Args size mismatch");

struct GrMppDqI8Args {
    device const uchar* w_q8;
    device int8_t* dst_i8;
    device float* dst_s;
    ulong row_bytes;
    int no;
    int ni;
};
static_assert(sizeof(GrMppDqI8Args) == 40, "GrMppDqI8Args size mismatch");

struct GrMppUpI8Args {
    device int8_t* lo_i8;
    device const float* lo_s;
    device int8_t* w_up_i8;
    device const float* w_up_s;
    device const half* xn_h;
    device float* out_mixed;
    int n_embd;
    int hc_lr;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppUpI8Args) == 64, "GrMppUpI8Args size mismatch");

// ---- 1. Rank #5: 1-TG-per-Row 4-Stream Register-Resident RMSNorm (+ Optional Residual Write) -> FP16 mqx_ ----
// Requires hc == 4, (n_embd & 3) == 0, n_embd <= 2048 (n4 <= 512 -> 2 float4s/thread -> 32 regs for 4 streams).
// Grid: {rows, 1, 1}, Threads: 256 (8 simdgroups).
template <bool WRITE_PREV, bool NO_XN>
kernel void poly_a10_gr_norm_half_4s_kernel(constant GrMppNorm4sArgs& a [[buffer(0)]],
                                            uint t [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 s_part[8];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong n4_u = ulong(n4);
    const ulong row_base4 = ulong(t) * 4ul * n4_u;

    device float4* r0 = reinterpret_cast<device float4*>(a.r_io) + row_base4;
    device float4* r1 = r0 + n4_u;
    device float4* r2 = r0 + 2ul * n4_u;
    device float4* r3 = r0 + 3ul * n4_u;

    device const float4* bo4 = WRITE_PREV
        ? (reinterpret_cast<device const float4*>(a.block_out) + ulong(t) * n4_u)
        : nullptr;

    float4 gwt = float4(0.0f);
    if (WRITE_PREV) {
        device const float* pinj = a.prev_inj + ulong(t) * 4ul;
        const float4 p4 = float4(pinj[0], pinj[1], pinj[2], pinj[3]);
        gwt = 2.0f / (1.0f + exp(-p4 * 0.25f));
    }

    float4 v0_0 = float4(0.0f), v1_0 = float4(0.0f), v2_0 = float4(0.0f), v3_0 = float4(0.0f);
    float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    float4 ss = float4(0.0f);

    const uint i4_0 = tid;
    if (i4_0 < n4) {
        float4 x0 = r0[i4_0];
        float4 x1 = r1[i4_0];
        float4 x2 = r2[i4_0];
        float4 x3 = r3[i4_0];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_0];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_0] = x0;
            r1[i4_0] = x1;
            r2[i4_0] = x2;
            r3[i4_0] = x3;
        }
        v0_0 = x0; v1_0 = x1; v2_0 = x2; v3_0 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const uint i4_1 = tid + 256u;
    if (i4_1 < n4) {
        float4 x0 = r0[i4_1];
        float4 x1 = r1[i4_1];
        float4 x2 = r2[i4_1];
        float4 x3 = r3[i4_1];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_1];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_1] = x0;
            r1[i4_1] = x1;
            r2[i4_1] = x2;
            r3[i4_1] = x3;
        }
        v0_1 = x0; v1_1 = x1; v2_1 = x2; v3_1 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const float4 wsum = float4(simd_sum(ss.x), simd_sum(ss.y), simd_sum(ss.z), simd_sum(ss.w));
    if ((tid & 31u) == 0u) s_part[tid >> 5u] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                          + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float4 rs = rsqrt(total_ss / float(n_embd) + float4(a.eps));

    if (NO_XN && tid == 0u) {
        device float* inv = a.inv_out + ulong(t) * 4ul;
        inv[0] = rs.x;
        inv[1] = rs.y;
        inv[2] = rs.z;
        inv[3] = rs.w;
    }

    device const float4* wn0 = reinterpret_cast<device const float4*>(a.w_norm);
    device const float4* wn1 = wn0 + n4_u;
    device const float4* wn2 = wn0 + 2ul * n4_u;
    device const float4* wn3 = wn0 + 3ul * n4_u;

    device half4* mq0 = reinterpret_cast<device half4*>(a.mq_out) + row_base4;
    device half4* mq1 = mq0 + n4_u;
    device half4* mq2 = mq0 + 2ul * n4_u;
    device half4* mq3 = mq0 + 3ul * n4_u;

    device float4* xn0 = NO_XN ? nullptr : (reinterpret_cast<device float4*>(a.xn_out) + row_base4);
    device float4* xn1 = NO_XN ? nullptr : (xn0 + n4_u);
    device float4* xn2 = NO_XN ? nullptr : (xn0 + 2ul * n4_u);
    device float4* xn3 = NO_XN ? nullptr : (xn0 + 3ul * n4_u);

    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);

    if (i4_0 < n4) {
        const float4 y0 = (v0_0 * rs.x) * wn0[i4_0];
        const float4 y1 = (v1_0 * rs.y) * wn1[i4_0];
        const float4 y2 = (v2_0 * rs.z) * wn2[i4_0];
        const float4 y3 = (v3_0 * rs.w) * wn3[i4_0];
        if (!NO_XN) {
            xn0[i4_0] = y0;
            xn1[i4_0] = y1;
            xn2[i4_0] = y2;
            xn3[i4_0] = y3;
        }
        mq0[i4_0] = half4(clamp(y0, lo_c, hi_c));
        mq1[i4_0] = half4(clamp(y1, lo_c, hi_c));
        mq2[i4_0] = half4(clamp(y2, lo_c, hi_c));
        mq3[i4_0] = half4(clamp(y3, lo_c, hi_c));
    }

    if (i4_1 < n4) {
        const float4 y0 = (v0_1 * rs.x) * wn0[i4_1];
        const float4 y1 = (v1_1 * rs.y) * wn1[i4_1];
        const float4 y2 = (v2_1 * rs.z) * wn2[i4_1];
        const float4 y3 = (v3_1 * rs.w) * wn3[i4_1];
        if (!NO_XN) {
            xn0[i4_1] = y0;
            xn1[i4_1] = y1;
            xn2[i4_1] = y2;
            xn3[i4_1] = y3;
        }
        mq0[i4_1] = half4(clamp(y0, lo_c, hi_c));
        mq1[i4_1] = half4(clamp(y1, lo_c, hi_c));
        mq2[i4_1] = half4(clamp(y2, lo_c, hi_c));
        mq3[i4_1] = half4(clamp(y3, lo_c, hi_c));
    }
}

template [[host_name("poly_a10_gr_norm_half_4s_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<false, false>) poly_a10_gr_norm_half_4s_kernel<false, false>;
template [[host_name("poly_a10_gr_norm_half_4s")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<false, true>) poly_a10_gr_norm_half_4s_kernel<false, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<true, false>) poly_a10_gr_norm_half_4s_kernel<true, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<true, true>) poly_a10_gr_norm_half_4s_kernel<true, true>;

// ---- 2. Step A: (Split +) Scaled SiLU -> FP16 lo_h (non-aliasing reuse of gr_lo_ / gr_lo_inj_) ----
// Grid: {ceil(rows / 4), 1, 1}, Threads: 256 (4 rows/TG, 64 threads/row).
template <bool SPLIT>
kernel void poly_a10_gr_silu_h_kernel(constant GrMppSiluArgs& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg * 4u + (tid >> 6u);
    if (row >= uint(a.rows)) return;
    const uint lane64 = tid & 63u;
    const int hc_lr = a.hc_lr;
    const int hc = a.hc;
    const float inv_hc = 1.0f / float(hc);
    const ulong src_stride = SPLIT ? ulong(hc_lr + hc) : ulong(hc_lr);

    device const float* src = a.src + ulong(row) * src_stride;
    device half4* dst4 = reinterpret_cast<device half4*>(a.lo_h + ulong(row) * ulong(hc_lr));

    if (SPLIT) {
        if (lane64 < uint(hc) && a.out_inj != nullptr) {
            a.out_inj[ulong(row) * ulong(hc) + ulong(lane64)] = src[ulong(hc_lr) + ulong(lane64)];
        }
    }

    const uint n4 = uint(hc_lr) >> 2u;
    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);
    for (uint i4 = lane64; i4 < n4; i4 += 64u) {
        const float4 s4 = float4(*reinterpret_cast<device const packed_float4*>(src + ulong(i4) * 4ul));
        const float4 v = s4 * inv_hc;
        const float4 y = v / (1.0f + exp(-v));
        dst4[i4] = half4(clamp(y, lo_c, hi_c));
    }
}

template [[host_name("poly_a10_gr_split_silu_h")]]
kernel decltype(poly_a10_gr_silu_h_kernel<true>) poly_a10_gr_silu_h_kernel<true>;
template [[host_name("poly_a10_gr_silu_h")]]
kernel decltype(poly_a10_gr_silu_h_kernel<false>) poly_a10_gr_silu_h_kernel<false>;

// ---- 3. Step B: Fast Q8_0 -> FP16 Weight Dequantization (reusing gr_gate_) ----
// 1 thread per 32-element Q8_0 block (34 bytes -> 64 bytes FP16).
// Grid: {ceil(no * (ni / 32) / 256), 1, 1}, Threads: 256.
kernel void poly_a10_dequant_q8_0_to_half(constant GrMppDqArgs& a [[buffer(0)]],
                                          uint gid [[thread_position_in_grid]]) {
    const uint nb = uint(a.ni) >> 5u;
    const ulong total_blks = ulong(a.no) * ulong(nb);
    if (ulong(gid) >= total_blks) return;

    const ulong row = ulong(gid) / ulong(nb);
    const uint blk = uint(ulong(gid) % ulong(nb));
    device const uchar* bl = a.w_q8 + row * a.row_bytes + ulong(blk) * 34ul;
    const half d = *reinterpret_cast<device const half*>(bl);
    device const packed_char4* qs = reinterpret_cast<device const packed_char4*>(bl + 2u);
    device half4* dst = reinterpret_cast<device half4*>(a.dst_h + row * ulong(a.ni) + ulong(blk << 5u));
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = half4(char4(qs[i])) * d;
    }
}

// ---- 4. Step C (Rank #1): Fused 4-Stream Metal 4 MPP Up-Projection + Sigmoid Gate-Mean ----
// Eliminates 128 MiB FP32 gr_gate_ write/read round-trip and 128 MiB r_io re-read by keeping each stream's
// [32, 64] gate tile in 8 KiB TGSM and fusing sigmoid + FP16 mqx_ (xn_h) reduction directly into float4 regs.
// Grid: {ceil(n_embd / 64), ceil(rows / 32), 1}, Threads: 128 (execution_simdgroups<4>).
kernel void poly_a10_gr_up_gate_mean_mpp_f16(constant GrMppUpArgs& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    const int c0 = int(tg.x) * 64;
    const int r0 = int(tg.y) * 32;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    threadgroup float4 s_gate_v[32 * 16];  // 8 KiB TGSM (16-byte aligned for float4 loads)
    threadgroup float* s_gate = reinterpret_cast<threadgroup float*>(s_gate_v);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        s_gate, dextents<int32_t, 2>(64, 32));

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_h, dextents<int32_t, 2>(a.hc_lr, a.rows));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_h, dextents<int32_t, 2>(a.hc_lr, a.n_embd));

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, float>();

    const uint r_local = uint(tid) >> 4u;    // 0..7
    const uint c4_local = uint(tid) & 15u;   // 0..15 (16 float4 cols = 64 cols)
    const int col = c0 + int(c4_local) * 4;
    const bool col_valid = (col < a.n_embd);

    float4 mix[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const ulong stream_w_elems = ulong(a.n_embd) * ulong(a.hc_lr);
    const ulong ne = ulong(a.n_embd);

    for (int s = 0; s < 4; ++s) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_s(
            a.w_up_h + ulong(s) * stream_w_elems,
            dextents<int32_t, 2>(a.hc_lr, a.n_embd));

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (int k0 = 0; k0 < a.hc_lr; k0 += 32) {
            auto mA = tLo.slice(k0, r0);
            auto mB = tW_s.slice(k0, c0);
            op.run(mA, mB, acc);
        }

        acc.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col_valid) {
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r_tile = int(r_local) + ri * 8;
                const int row = r0 + r_tile;
                if (row < a.rows) {
                    const float4 g4 = s_gate_v[r_tile * 16 + int(c4_local)];
                    const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                    const half4 xh4 = *reinterpret_cast<device const half4*>(a.xn_h + x_idx);
                    const float4 sig = 1.0f / (1.0f + exp(-clamp(g4, float4(-80.0f), float4(80.0f))));
                    mix[ri] = fma(float4(xh4), sig, mix[ri]);
                }
            }
        }

        if (s < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (col_valid) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < 4; ++ri) {
            const int r_tile = int(r_local) + ri * 8;
            const int row = r0 + r_tile;
            if (row < a.rows) {
                const ulong out_idx = ulong(row) * ne + ulong(col);
                *reinterpret_cast<device float4*>(a.out_mixed + out_idx) = 0.25f * mix[ri];
            }
        }
    }
}

// ---- 5. Dual-Output 4-Stream RMSNorm -> FP16 mqx_ + Row-INT8 (X_i8, Xs) (STRATA_METAL_GR_PREFILL_I8=1) ----
// Bit-exact with poly_a10_gr_{write_}norm_half_4s followed by poly_half_to_i8_row.
// Grid: {rows, 1, 1}, Threads: 256 (8 simdgroups).
static inline uint gr_h4_to_i8_pack(half4 h, float inv) {
    const char4 q = char4(clamp(rint(float4(h) * inv), float4(-127.0f), float4(127.0f)));
    return as_type<uint>(q);
}

static inline float4 gr_inj_stream_raw_8(device const uchar* w_inj0, ulong row_bytes,
                                         uint col, float4 y0, float4 y1) {
    const float4 fy0 = select(float4(0.0f), y0, isfinite(y0));
    const float4 fy1 = select(float4(0.0f), y1, isfinite(y1));
    const uint blk = col >> 5u;
    const uint in_blk = col & 31u;
    const ulong d_off = ulong(blk) * 34ul;
    const ulong q0_off = d_off + 2ul + ulong(in_blk);
    const ulong q1_off = q0_off + 4ul;
    float4 res;
    device const uchar* wr = w_inj0;
    float d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    char4 c0 = char4(*reinterpret_cast<device const packed_char4*>(wr + q0_off));
    char4 c1 = char4(*reinterpret_cast<device const packed_char4*>(wr + q1_off));
    res.x = (dot(fy0, float4(c0)) + dot(fy1, float4(c1))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    c0 = char4(*reinterpret_cast<device const packed_char4*>(wr + q0_off));
    c1 = char4(*reinterpret_cast<device const packed_char4*>(wr + q1_off));
    res.y = (dot(fy0, float4(c0)) + dot(fy1, float4(c1))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    c0 = char4(*reinterpret_cast<device const packed_char4*>(wr + q0_off));
    c1 = char4(*reinterpret_cast<device const packed_char4*>(wr + q1_off));
    res.z = (dot(fy0, float4(c0)) + dot(fy1, float4(c1))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    c0 = char4(*reinterpret_cast<device const packed_char4*>(wr + q0_off));
    c1 = char4(*reinterpret_cast<device const packed_char4*>(wr + q1_off));
    res.w = (dot(fy0, float4(c0)) + dot(fy1, float4(c1))) * d;
    return res;
}

static inline float4 gr_inj_stream_k8_8(device const uchar* w_inj0, ulong row_bytes,
                                        uint col, float4 y0, float4 y1) {
    const float4 fy0 = select(float4(0.0f), y0, isfinite(y0));
    const float4 fy1 = select(float4(0.0f), y1, isfinite(y1));
    const uint sb = col >> 8u;
    const uint in_sb = col & 255u;
    const uint blk = in_sb >> 5u;
    const uint in_blk = in_sb & 31u;
    const uint p = blk >> 1u;
    const uint is_hi_blk = blk & 1u;
    const uint is_hi_half = (in_blk >> 4u) & 1u;
    const uint q0 = (in_blk >> 2u) & 3u;
    const uint widx0 = (((p << 2u) + q0) << 2u) + (is_hi_blk << 1u) + is_hi_half;
    const ulong sb_off = ulong(sb) * 272ul;
    const ulong d_off = sb_off + 256ul + ulong(blk) * 2ul;
    const ulong q0_off = sb_off + ulong(widx0) * 4ul;
    const ulong q1_off = q0_off + 16ul;
    float4 res;
    device const uchar* wr = w_inj0;
    float d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    uint p0 = *reinterpret_cast<device const uint*>(wr + q0_off);
    uint p1 = *reinterpret_cast<device const uint*>(wr + q1_off);
    res.x = (dot(fy0, float4(as_type<char4>(p0))) + dot(fy1, float4(as_type<char4>(p1)))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    p0 = *reinterpret_cast<device const uint*>(wr + q0_off);
    p1 = *reinterpret_cast<device const uint*>(wr + q1_off);
    res.y = (dot(fy0, float4(as_type<char4>(p0))) + dot(fy1, float4(as_type<char4>(p1)))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    p0 = *reinterpret_cast<device const uint*>(wr + q0_off);
    p1 = *reinterpret_cast<device const uint*>(wr + q1_off);
    res.z = (dot(fy0, float4(as_type<char4>(p0))) + dot(fy1, float4(as_type<char4>(p1)))) * d;
    wr += row_bytes;
    d = float(*reinterpret_cast<device const half*>(wr + d_off));
    d = isfinite(d) ? d : 0.0f;
    p0 = *reinterpret_cast<device const uint*>(wr + q0_off);
    p1 = *reinterpret_cast<device const uint*>(wr + q1_off);
    res.w = (dot(fy0, float4(as_type<char4>(p0))) + dot(fy1, float4(as_type<char4>(p1)))) * d;
    return res;
}

static inline void gr_moe_combine_pair(device const half* ye_h, device const float4* sh_fo4,
                                       threadgroup const int* s_pos, threadgroup const float* s_wts,
                                       uint topk, uint n4, uint tid, float sg_w,
                                       thread float4& bo0, thread float4& bo1) {
    const uint i4_0 = tid << 1u;
    const uint i4_1 = i4_0 + 1u;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if ((n4 & 1u) == 0u) {
        const ulong n8_u = ulong(n4 >> 1u);
        device const uint4* ye8 = reinterpret_cast<device const uint4*>(ye_h);
        if (topk == 8u) {
#pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const int rp = s_pos[k];
                const float wv = s_wts[k];
                if (rp >= 0 && wv != 0.0f && isfinite(wv)) {
                    const uint4 raw = ye8[ulong(rp) * n8_u + ulong(tid)];
                    const float4 e0 = float4(half4(as_type<half2>(raw.x), as_type<half2>(raw.y)));
                    const float4 e1 = float4(half4(as_type<half2>(raw.z), as_type<half2>(raw.w)));
                    acc0 = fma(float4(wv), select(float4(0.0f), e0, isfinite(e0)), acc0);
                    acc1 = fma(float4(wv), select(float4(0.0f), e1, isfinite(e1)), acc1);
                }
            }
        } else {
            for (uint k = 0u; k < topk; ++k) {
                const int rp = s_pos[k];
                const float wv = s_wts[k];
                if (rp >= 0 && wv != 0.0f && isfinite(wv)) {
                    const uint4 raw = ye8[ulong(rp) * n8_u + ulong(tid)];
                    const float4 e0 = float4(half4(as_type<half2>(raw.x), as_type<half2>(raw.y)));
                    const float4 e1 = float4(half4(as_type<half2>(raw.z), as_type<half2>(raw.w)));
                    acc0 = fma(float4(wv), select(float4(0.0f), e0, isfinite(e0)), acc0);
                    acc1 = fma(float4(wv), select(float4(0.0f), e1, isfinite(e1)), acc1);
                }
            }
        }
        bo0 = sh_fo4[i4_0] * sg_w + acc0;
        bo1 = sh_fo4[i4_1] * sg_w + acc1;
    } else {
        device const half4* ye4 = reinterpret_cast<device const half4*>(ye_h);
        const ulong n4_u = ulong(n4);
        for (uint k = 0u; k < topk; ++k) {
            const int rp = s_pos[k];
            const float wv = s_wts[k];
            if (rp >= 0 && wv != 0.0f && isfinite(wv)) {
                device const half4* yr = ye4 + ulong(rp) * n4_u;
                const float4 e0 = float4(yr[i4_0]);
                acc0 = fma(float4(wv), select(float4(0.0f), e0, isfinite(e0)), acc0);
                if (i4_1 < n4) {
                    const float4 e1 = float4(yr[i4_1]);
                    acc1 = fma(float4(wv), select(float4(0.0f), e1, isfinite(e1)), acc1);
                }
            }
        }
        bo0 = sh_fo4[i4_0] * sg_w + acc0;
        if (i4_1 < n4) bo1 = sh_fo4[i4_1] * sg_w + acc1;
    }
}

template <bool NO_XN, int INJ_MODE>
static inline void gr_norm_stream_pair(float4 v_0, float4 v_1, float rs_s,
                                       device const float4* wn_s, device half4* mq_s, device float4* xn_s,
                                       device const uchar* w_inj0, ulong row_bytes, uint col_s,
                                       uint i4_0, uint i4_1, uint n4, bool contig_pair,
                                       thread half4& h_0, thread half4& h_1,
                                       thread float& amax, thread float4& inj_sum) {
    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);
    if (contig_pair && i4_1 < n4) {
        const float4 y0 = (v_0 * rs_s) * wn_s[i4_0];
        const float4 y1 = (v_1 * rs_s) * wn_s[i4_1];
        if (INJ_MODE == 1) {
            inj_sum += gr_inj_stream_raw_8(w_inj0, row_bytes, col_s, y0, y1);
        } else if (INJ_MODE == 2) {
            inj_sum += gr_inj_stream_k8_8(w_inj0, row_bytes, col_s, y0, y1);
        }
        if (!NO_XN) {
            xn_s[i4_0] = y0;
            xn_s[i4_1] = y1;
        }
        const half4 m0 = half4(clamp(y0, lo_c, hi_c));
        const half4 m1 = half4(clamp(y1, lo_c, hi_c));
        const uint4 mpack = uint4(as_type<uint>(m0.xy), as_type<uint>(m0.zw),
                                  as_type<uint>(m1.xy), as_type<uint>(m1.zw));
        reinterpret_cast<device uint4*>(mq_s)[i4_0 >> 1u] = mpack;
        h_0 = select(half4(0.0h), m0, isfinite(m0));
        h_1 = select(half4(0.0h), m1, isfinite(m1));
        const half4 a4 = max(abs(h_0), abs(h_1));
        amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
        return;
    }
    if (i4_0 < n4) {
        const float4 y0 = (v_0 * rs_s) * wn_s[i4_0];
        if (!NO_XN) xn_s[i4_0] = y0;
        const half4 m0 = half4(clamp(y0, lo_c, hi_c));
        mq_s[i4_0] = m0;
        h_0 = select(half4(0.0h), m0, isfinite(m0));
        const half4 a4 = abs(h_0);
        amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
    }
    if (i4_1 < n4) {
        const float4 y1 = (v_1 * rs_s) * wn_s[i4_1];
        if (!NO_XN) xn_s[i4_1] = y1;
        const half4 m1 = half4(clamp(y1, lo_c, hi_c));
        mq_s[i4_1] = m1;
        h_1 = select(half4(0.0h), m1, isfinite(m1));
        const half4 a4 = abs(h_1);
        amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
    }
}

template <bool WRITE_PREV, bool NO_XN, int INJ_MODE, bool COMBINE_MOE>
kernel void poly_a10_gr_norm_half_4s_i8_kernel(constant GrMppNorm4sI8Args& a [[buffer(0)]],
                                               uint t [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr bool HAS_INJ = (INJ_MODE != 0);
    constexpr bool CONTIG = (HAS_INJ || COMBINE_MOE);
    threadgroup float4 s_part[8];
    threadgroup float s_max[8];
    threadgroup float4 s_inj[HAS_INJ ? 8 : 1];
    threadgroup int s_pos[COMBINE_MOE ? 16 : 1];
    threadgroup float s_wts[COMBINE_MOE ? 16 : 1];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong n4_u = ulong(n4);
    const ulong row_base4 = ulong(t) * 4ul * n4_u;

    float sg_w = 0.0f;
    if (COMBINE_MOE) {
        if (tid < a.moe_topk) {
            const ulong idx = ulong(t) * ulong(a.moe_topk) + ulong(tid);
            s_pos[tid] = a.moe_pos[idx];
            s_wts[tid] = a.moe_wts[idx];
        }
        sg_w = a.sh_sg[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* r_base = reinterpret_cast<device float4*>(a.r_io) + row_base4;
    device const float4* bo4 = WRITE_PREV
        ? (reinterpret_cast<device const float4*>(a.block_out) + ulong(t) * n4_u)
        : nullptr;

    float4 gwt = float4(0.0f);
    if (WRITE_PREV) {
        device const float* pinj = a.prev_inj + ulong(t) * 4ul;
        const float4 p4 = float4(pinj[0], pinj[1], pinj[2], pinj[3]);
        gwt = 2.0f / (1.0f + exp(-p4 * 0.25f));
    }

    const uint i4_0 = CONTIG ? (tid << 1u) : tid;
    const uint i4_1 = CONTIG ? (i4_0 + 1u) : (tid + 256u);

    float4 bo_0 = float4(0.0f), bo_1 = float4(0.0f);
    if (COMBINE_MOE) {
        if (i4_0 < n4) {
            gr_moe_combine_pair(a.ye_h, bo4, s_pos, s_wts, a.moe_topk, n4, tid, sg_w, bo_0, bo_1);
        }
    } else if (WRITE_PREV) {
        if (i4_0 < n4) bo_0 = bo4[i4_0];
        if (i4_1 < n4) bo_1 = bo4[i4_1];
    }

    float4 v0_0 = float4(0.0f), v1_0 = float4(0.0f), v2_0 = float4(0.0f), v3_0 = float4(0.0f);
    float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    float4 ss = float4(0.0f);

    if (CONTIG) {
        if (i4_1 < n4) {
            // Stream-by-stream adjacent float4 pairs (32 B/thread = 8 full 128 B lines/SG) for full write-combine.
            float4 a0 = r_base[i4_0];
            float4 a1 = r_base[i4_1];
            if (WRITE_PREV) {
                a0 = fma(bo_0, gwt.x, a0);
                a1 = fma(bo_1, gwt.x, a1);
                r_base[i4_0] = a0;
                r_base[i4_1] = a1;
            }
            v0_0 = a0; v0_1 = a1;
            ss.x = dot(a0, a0) + dot(a1, a1);

            device float4* r1 = r_base + n4_u;
            a0 = r1[i4_0]; a1 = r1[i4_1];
            if (WRITE_PREV) {
                a0 = fma(bo_0, gwt.y, a0);
                a1 = fma(bo_1, gwt.y, a1);
                r1[i4_0] = a0;
                r1[i4_1] = a1;
            }
            v1_0 = a0; v1_1 = a1;
            ss.y = dot(a0, a0) + dot(a1, a1);

            device float4* r2 = r_base + 2ul * n4_u;
            a0 = r2[i4_0]; a1 = r2[i4_1];
            if (WRITE_PREV) {
                a0 = fma(bo_0, gwt.z, a0);
                a1 = fma(bo_1, gwt.z, a1);
                r2[i4_0] = a0;
                r2[i4_1] = a1;
            }
            v2_0 = a0; v2_1 = a1;
            ss.z = dot(a0, a0) + dot(a1, a1);

            device float4* r3 = r_base + 3ul * n4_u;
            a0 = r3[i4_0]; a1 = r3[i4_1];
            if (WRITE_PREV) {
                a0 = fma(bo_0, gwt.w, a0);
                a1 = fma(bo_1, gwt.w, a1);
                r3[i4_0] = a0;
                r3[i4_1] = a1;
            }
            v3_0 = a0; v3_1 = a1;
            ss.w = dot(a0, a0) + dot(a1, a1);
        } else if (i4_0 < n4) {
            float4 x0 = r_base[i4_0];
            float4 x1 = r_base[n4_u + i4_0];
            float4 x2 = r_base[2ul * n4_u + i4_0];
            float4 x3 = r_base[3ul * n4_u + i4_0];
            if (WRITE_PREV) {
                x0 = fma(bo_0, gwt.x, x0);
                x1 = fma(bo_0, gwt.y, x1);
                x2 = fma(bo_0, gwt.z, x2);
                x3 = fma(bo_0, gwt.w, x3);
                r_base[i4_0] = x0;
                r_base[n4_u + i4_0] = x1;
                r_base[2ul * n4_u + i4_0] = x2;
                r_base[3ul * n4_u + i4_0] = x3;
            }
            v0_0 = x0; v1_0 = x1; v2_0 = x2; v3_0 = x3;
            ss.x = dot(x0, x0); ss.y = dot(x1, x1); ss.z = dot(x2, x2); ss.w = dot(x3, x3);
        }
    } else {
        if (i4_0 < n4) {
            float4 x0 = r_base[i4_0];
            float4 x1 = r_base[n4_u + i4_0];
            float4 x2 = r_base[2ul * n4_u + i4_0];
            float4 x3 = r_base[3ul * n4_u + i4_0];
            if (WRITE_PREV) {
                x0 = fma(bo_0, gwt.x, x0);
                x1 = fma(bo_0, gwt.y, x1);
                x2 = fma(bo_0, gwt.z, x2);
                x3 = fma(bo_0, gwt.w, x3);
                r_base[i4_0] = x0;
                r_base[n4_u + i4_0] = x1;
                r_base[2ul * n4_u + i4_0] = x2;
                r_base[3ul * n4_u + i4_0] = x3;
            }
            v0_0 = x0; v1_0 = x1; v2_0 = x2; v3_0 = x3;
            ss.x += dot(x0, x0);
            ss.y += dot(x1, x1);
            ss.z += dot(x2, x2);
            ss.w += dot(x3, x3);
        }

        if (i4_1 < n4) {
            float4 x0 = r_base[i4_1];
            float4 x1 = r_base[n4_u + i4_1];
            float4 x2 = r_base[2ul * n4_u + i4_1];
            float4 x3 = r_base[3ul * n4_u + i4_1];
            if (WRITE_PREV) {
                x0 = fma(bo_1, gwt.x, x0);
                x1 = fma(bo_1, gwt.y, x1);
                x2 = fma(bo_1, gwt.z, x2);
                x3 = fma(bo_1, gwt.w, x3);
                r_base[i4_1] = x0;
                r_base[n4_u + i4_1] = x1;
                r_base[2ul * n4_u + i4_1] = x2;
                r_base[3ul * n4_u + i4_1] = x3;
            }
            v0_1 = x0; v1_1 = x1; v2_1 = x2; v3_1 = x3;
            ss.x += dot(x0, x0);
            ss.y += dot(x1, x1);
            ss.z += dot(x2, x2);
            ss.w += dot(x3, x3);
        }
    }

    const float4 wsum = float4(simd_sum(ss.x), simd_sum(ss.y), simd_sum(ss.z), simd_sum(ss.w));
    if ((tid & 31u) == 0u) s_part[tid >> 5u] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                          + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float4 rs = rsqrt(total_ss / float(n_embd) + float4(a.eps));

    if (NO_XN && tid == 0u) {
        device float* inv = a.inv_out + ulong(t) * 4ul;
        inv[0] = rs.x;
        inv[1] = rs.y;
        inv[2] = rs.z;
        inv[3] = rs.w;
    }

    device const float4* wn_base = reinterpret_cast<device const float4*>(a.w_norm);
    device half4* mq_base = reinterpret_cast<device half4*>(a.mq_out) + row_base4;
    device float4* xn_base = NO_XN ? nullptr : (reinterpret_cast<device float4*>(a.xn_out) + row_base4);
    device const uchar* w_inj0 = HAS_INJ ? (a.w_down_inj + a.w_inj_byte_off) : nullptr;
    const uint c_base = tid << 3u;
    const uint ne_u = uint(n_embd);

    half4 h0_0 = half4(0.0h), h1_0 = half4(0.0h), h2_0 = half4(0.0h), h3_0 = half4(0.0h);
    half4 h0_1 = half4(0.0h), h1_1 = half4(0.0h), h2_1 = half4(0.0h), h3_1 = half4(0.0h);
    float amax = 0.0f;
    float4 inj_sum = float4(0.0f);

    const bool vec_pair = CONTIG && ((n4 & 1u) == 0u);
    gr_norm_stream_pair<NO_XN, INJ_MODE>(
        v0_0, v0_1, rs.x, wn_base, mq_base, xn_base, w_inj0, a.w_inj_row_bytes, c_base,
        i4_0, i4_1, n4, vec_pair, h0_0, h0_1, amax, inj_sum);
    gr_norm_stream_pair<NO_XN, INJ_MODE>(
        v1_0, v1_1, rs.y, wn_base + n4_u, mq_base + n4_u, NO_XN ? nullptr : (xn_base + n4_u),
        w_inj0, a.w_inj_row_bytes, c_base + ne_u, i4_0, i4_1, n4, vec_pair, h1_0, h1_1, amax, inj_sum);
    gr_norm_stream_pair<NO_XN, INJ_MODE>(
        v2_0, v2_1, rs.z, wn_base + 2ul * n4_u, mq_base + 2ul * n4_u, NO_XN ? nullptr : (xn_base + 2ul * n4_u),
        w_inj0, a.w_inj_row_bytes, c_base + 2u * ne_u, i4_0, i4_1, n4, vec_pair, h2_0, h2_1, amax, inj_sum);
    gr_norm_stream_pair<NO_XN, INJ_MODE>(
        v3_0, v3_1, rs.w, wn_base + 3ul * n4_u, mq_base + 3ul * n4_u, NO_XN ? nullptr : (xn_base + 3ul * n4_u),
        w_inj0, a.w_inj_row_bytes, c_base + 3u * ne_u, i4_0, i4_1, n4, vec_pair, h3_0, h3_1, amax, inj_sum);

    const float sg_max = simd_max(amax);
    if ((tid & 31u) == 0u) s_max[tid >> 5u] = sg_max;
    if (HAS_INJ) {
        const float4 sg_inj = float4(simd_sum(inj_sum.x), simd_sum(inj_sum.y),
                                     simd_sum(inj_sum.z), simd_sum(inj_sum.w));
        if ((tid & 31u) == 0u) s_inj[tid >> 5u] = sg_inj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (HAS_INJ && tid == 0u) {
        const float4 tot_inj = ((s_inj[0] + s_inj[1]) + (s_inj[2] + s_inj[3]))
                             + ((s_inj[4] + s_inj[5]) + (s_inj[6] + s_inj[7]));
        device float* oi = a.out_inj + ulong(t) * 4ul;
        oi[0] = tot_inj.x;
        oi[1] = tot_inj.y;
        oi[2] = tot_inj.z;
        oi[3] = tot_inj.w;
    }

    const float row_max = max(max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3])),
                              max(max(s_max[4], s_max[5]), max(s_max[6], s_max[7])));
    if (tid == 0u) a.xs_out[t] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    device uint* q_base = reinterpret_cast<device uint*>(a.x_i8_out) + row_base4;
    if (vec_pair && i4_1 < n4) {
        const ulong tid_u = ulong(tid);
        const ulong n8_u = n4_u >> 1u;
        device uint2* q8 = reinterpret_cast<device uint2*>(q_base);
        q8[tid_u] = uint2(gr_h4_to_i8_pack(h0_0, inv), gr_h4_to_i8_pack(h0_1, inv));
        q8[n8_u + tid_u] = uint2(gr_h4_to_i8_pack(h1_0, inv), gr_h4_to_i8_pack(h1_1, inv));
        q8[2ul * n8_u + tid_u] = uint2(gr_h4_to_i8_pack(h2_0, inv), gr_h4_to_i8_pack(h2_1, inv));
        q8[3ul * n8_u + tid_u] = uint2(gr_h4_to_i8_pack(h3_0, inv), gr_h4_to_i8_pack(h3_1, inv));
    } else {
        if (i4_0 < n4) {
            q_base[i4_0] = gr_h4_to_i8_pack(h0_0, inv);
            q_base[n4_u + i4_0] = gr_h4_to_i8_pack(h1_0, inv);
            q_base[2ul * n4_u + i4_0] = gr_h4_to_i8_pack(h2_0, inv);
            q_base[3ul * n4_u + i4_0] = gr_h4_to_i8_pack(h3_0, inv);
        }
        if (i4_1 < n4) {
            q_base[i4_1] = gr_h4_to_i8_pack(h0_1, inv);
            q_base[n4_u + i4_1] = gr_h4_to_i8_pack(h1_1, inv);
            q_base[2ul * n4_u + i4_1] = gr_h4_to_i8_pack(h2_1, inv);
            q_base[3ul * n4_u + i4_1] = gr_h4_to_i8_pack(h3_1, inv);
        }
    }
}

template [[host_name("poly_a10_gr_norm_half_4s_i8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, false, 0, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, false, 0, false>;
template [[host_name("poly_a10_gr_norm_half_4s_i8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, true, 0, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, true, 0, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 0, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 0, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 0, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 0, false>;

template [[host_name("poly_a10_gr_norm_half_4s_i8_inj_raw_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, false, 1, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, false, 1, false>;
template [[host_name("poly_a10_gr_norm_half_4s_i8_inj_raw")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, true, 1, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, true, 1, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_inj_raw_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 1, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 1, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_inj_raw")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 1, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 1, false>;

template [[host_name("poly_a10_gr_norm_half_4s_i8_inj_k8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, false, 2, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, false, 2, false>;
template [[host_name("poly_a10_gr_norm_half_4s_i8_inj_k8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, true, 2, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, true, 2, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_inj_k8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 2, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 2, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_inj_k8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 2, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 2, false>;

template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 0, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 0, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 0, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 0, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine_inj_raw_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 1, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 1, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine_inj_raw")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 1, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 1, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine_inj_k8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false, 2, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, false, 2, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_combine_inj_k8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true, 2, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, true, 2, true>;

// ---- 5b. Zero-TGSM Shared-Expert Scalar Gate Sigmoid (Sub-3b) ----
// Computes sg_out[row] = sigmoid(dot(w_gate, xn[row])) without reading/writing fo_.
// Grid: {ceil(rows / 8), 1, 1}, Threads: 256 (8 simdgroups, 1 SG = 32 lanes per row).
kernel void poly_a10_shexp_gate_sig_f32(constant GrShexpGateSigArgs& a [[buffer(0)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 8u + uint(sg);
    if (row >= uint(a.rows)) return;
    const uint n4 = uint(a.n_embd) >> 2u;
    device const float4* wg4 = reinterpret_cast<device const float4*>(a.w_gate);
    device const float4* xn4 = reinterpret_cast<device const float4*>(a.xn + ulong(row) * ulong(a.n_embd));
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint i = uint(lane);
    for (; i + 96u < n4; i += 128u) {
        s0 += dot(wg4[i],       xn4[i]);
        s1 += dot(wg4[i + 32u], xn4[i + 32u]);
        s2 += dot(wg4[i + 64u], xn4[i + 64u]);
        s3 += dot(wg4[i + 96u], xn4[i + 96u]);
    }
    for (; i < n4; i += 32u) {
        s0 += dot(wg4[i], xn4[i]);
    }
    const float tot = simd_sum((s0 + s1) + (s2 + s3));
    if (lane == 0u) {
        a.sg_out[row] = 1.0f / (1.0f + exp(-tot));
    }
}

// ---- 5c. Fail-Safe Deferred MoE Combine Flush (Sub-3b fallback) ----
// Materializes fo[t, d] = fo[t, d] * sg[t] + sum_{k=0..topk-1} wts[t,k] * ye_h[pos[t,k], d].
// Grid: {n_tok, ceil((n_embd/4) / 256), 1}, Threads: 256.
kernel void poly_a10_moe_combine_f16_sg(constant GrMoeCombineFlushArgs& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n4 = a.n_embd >> 2u;
    const uint d4 = tg.y * 256u + uint(tid);
    if (t >= a.n_tok || d4 >= n4) return;
    device const half4* ye4 = reinterpret_cast<device const half4*>(a.ye_h);
    device float4* fo4 = reinterpret_cast<device float4*>(a.fo) + ulong(t) * ulong(n4);
    const ulong base = ulong(t) * ulong(a.topk);
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < a.topk; ++k) {
        const int rp = a.pos[base + k];
        const float wv = a.wts[base + k];
        if (rp >= 0 && wv != 0.0f && isfinite(wv)) {
            const float4 ev = float4(ye4[ulong(rp) * ulong(n4) + ulong(d4)]);
            acc = fma(float4(wv), select(float4(0.0f), ev, isfinite(ev)), acc);
        }
    }
    const float sg_w = (a.sg != nullptr) ? a.sg[t] : 1.0f;
    fo4[d4] = fo4[d4] * sg_w + acc;
}

// ---- 6. Step A1: Zero-Barrier, Zero-TGSM (Split +) Scaled SiLU -> K=256 INT8 + Scales ----
// Grid: {ceil(rows * (hc_lr / 256) / 8), 1, 1}, Threads: 256 (8 simdgroups, 1 SG = 32 lanes per 256-elem group).
template <bool SPLIT>
kernel void poly_a10_gr_silu_i8_k256_kernel(constant GrMppSiluI8Args& a [[buffer(0)]],
                                            uint tg [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.hc_lr >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.rows) * ulong(ngrp)) return;

    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid - row * ulong(ngrp));
    const ulong src_stride = SPLIT ? ulong(a.hc_lr + a.hc) : ulong(a.hc_lr);
    device const float* src_row = a.src + row * src_stride;

    if (SPLIT && g == 0u && uint(lane) < uint(a.hc) && a.out_inj != nullptr) {
        a.out_inj[row * ulong(a.hc) + ulong(lane)] = src_row[ulong(a.hc_lr) + ulong(lane)];
    }

    device const float* src_g = src_row + ulong(g) * 256ul + ulong(lane) * 8ul;
    const float4 s0 = float4(*reinterpret_cast<device const packed_float4*>(src_g));
    const float4 s1 = float4(*reinterpret_cast<device const packed_float4*>(src_g + 4u));

    const float inv_hc = 1.0f / float(a.hc);
    const float4 v0 = s0 * inv_hc;
    const float4 v1 = s1 * inv_hc;
    float4 y0 = v0 / (1.0f + exp(-v0));
    float4 y1 = v1 / (1.0f + exp(-v1));
    y0 = select(float4(0.0f), y0, isfinite(y0));
    y1 = select(float4(0.0f), y1, isfinite(y1));

    const float4 a4 = max(abs(y0), abs(y1));
    float amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
    amax = simd_max(amax);
    if (lane == 0u) a.lo_s[gid] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    const char4 q0 = char4(clamp(rint(y0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(y1 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint2*>(a.lo_i8 + gid * 256ul + ulong(lane) * 8ul) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
}

template [[host_name("poly_a10_gr_split_silu_i8_k256")]]
kernel decltype(poly_a10_gr_silu_i8_k256_kernel<true>) poly_a10_gr_silu_i8_k256_kernel<true>;
template [[host_name("poly_a10_gr_silu_i8_k256")]]
kernel decltype(poly_a10_gr_silu_i8_k256_kernel<false>) poly_a10_gr_silu_i8_k256_kernel<false>;

// ---- 7. Step A2: Zero-Barrier, Zero-TGSM Q8_0 / TileQ8_0_K8 -> K=256 INT8 + Scales ----
// Grid: {ceil(no * (ni / 256) / 8), 1, 1}, Threads: 256 (1 SG = 32 lanes per 256-elem group, 4 lanes/block).
static inline uint gr_q8_rescale_pack4(char4 q, float sc) {
    const char4 r = char4(clamp(rint(float4(q) * sc), float4(-127.0f), float4(127.0f)));
    return as_type<uint>(r);
}

kernel void poly_a10_dequant_q8_0_to_i8_k256(constant GrMppDqI8Args& a [[buffer(0)]],
                                             uint tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;

    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid - row * ulong(ngrp));
    const uint blk = uint(lane) >> 2u;   // 0..7 (32-elem Q8_0 block within 256-elem group)
    const uint sub = uint(lane) & 3u;    // 0..3 (8-elem chunk within 32-elem block)

    device const uchar* bl = a.w_q8 + row * a.row_bytes + ulong((g << 3u) + blk) * 34ul;
    float d = float(*reinterpret_cast<device const half*>(bl));
    if (!isfinite(d)) d = 0.0f;
    device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bl + 2u + sub * 8u);
    const char4 c0 = char4(qp[0]);
    const char4 c1 = char4(qp[1]);

    const short4 m4 = max(abs(short4(c0)), abs(short4(c1)));
    const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
    float amax = fabs(d) * float(qmax);
    amax = simd_max(amax);
    if (lane == 0u) a.dst_s[gid] = amax * (1.0f / 127.0f);

    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    float sc = d * inv;
    if (!isfinite(sc)) sc = 0.0f;
    *reinterpret_cast<device uint2*>(a.dst_i8 + gid * 256ul + ulong(lane) * 8ul) =
        uint2(gr_q8_rescale_pack4(c0, sc), gr_q8_rescale_pack4(c1, sc));
}

// PlanarPackFormat::Q8_0_K8 layout (repack.metal):
// Each 256-elem tile is 272 B = 16 uint4s (tile[4*p + q], p=0..3, q=0..3) + 8 half scales d8[0..7].
//   tile[4*p + q].xy -> blk = 2*p   (elems blk*32 + 4*q .. +3, blk*32 + 16 + 4*q .. +3)
//   tile[4*p + q].zw -> blk = 2*p+1 (elems blk*32 + 4*q .. +3, blk*32 + 16 + 4*q .. +3)
kernel void poly_a10_dequant_q8_0_k8_to_i8_k256(constant GrMppDqI8Args& a [[buffer(0)]],
                                                uint tg [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;

    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w_q8 + gid * 272ul);
    device const half* d8 = reinterpret_cast<device const half*>(tile + 16);

    const uint blk = uint(lane) >> 2u;    // 0..7
    const uint q = uint(lane) & 3u;       // 0..3
    const uint p = blk >> 1u;             // 0..3
    const uint is_hi = blk & 1u;          // 0..1
    const uint word = (p << 2u) + q;      // 0..15

    const uint2 u2 = reinterpret_cast<device const uint2*>(tile)[(word << 1u) + is_hi];
    const char4 c0 = as_type<char4>(u2.x);
    const char4 c1 = as_type<char4>(u2.y);

    float d = float(d8[blk]);
    if (!isfinite(d)) d = 0.0f;

    const short4 m4 = max(abs(short4(c0)), abs(short4(c1)));
    const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
    float amax = fabs(d) * float(qmax);
    amax = simd_max(amax);
    if (lane == 0u) a.dst_s[gid] = amax * (1.0f / 127.0f);

    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    float sc = d * inv;
    if (!isfinite(sc)) sc = 0.0f;

    device uint* dst_u = reinterpret_cast<device uint*>(a.dst_i8 + gid * 256ul);
    dst_u[(blk << 3u) + q] = gr_q8_rescale_pack4(c0, sc);
    dst_u[(blk << 3u) + 4u + q] = gr_q8_rescale_pack4(c1, sc);
}

// ---- 8. Step A3: Zero-TGSM, Zero-Barrier INT8 MPP Up-Projection + Sigmoid Gate-Mean ----
// Grid: {ceil(n_embd / 64), ceil(rows / 64), 1}, Threads: 128 (4 SGs = 2x2 of 32x32x256 execution_simdgroup).
kernel void poly_a10_gr_up_gate_mean_mpp_i8(constant GrMppUpI8Args& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const int sgm = int(sg) >> 1;
    const int sgn = int(sg) & 1;
    const int r0 = int(tg.y) * 64 + sgm * 32;
    const int c0 = int(tg.x) * 64 + sgn * 32;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_i8, dextents<int32_t, 2>(a.hc_lr, a.rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_i8, dextents<int32_t, 2>(a.hc_lr, a.n_embd));
    constexpr auto desc = matmul2d_descriptor(32, 32, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint ngrp = uint(a.hc_lr >> 8);
    const ulong ne = ulong(a.n_embd);
    const ulong stream_w_elems = ne * ulong(a.hc_lr);
    const ulong stream_ws_elems = ne * ulong(ngrp);

    bool fast_layout = (ci.get_capacity() == 32);
    ushort m_idx[4] = {0, 0, 0, 0};
    ushort n_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (fast_layout) {
        constexpr uint16_t m_src[4] = {0, 4, 16, 20};
        constexpr uint16_t n_src[8] = {0, 1, 2, 3, 8, 9, 10, 11};
        for (uint16_t k = 0; k < 4; ++k) {
            if (!ci.is_valid_element(m_src[k])) { fast_layout = false; break; }
            const auto ix = ci.get_multidimensional_index(m_src[k]);
            if (uint(ix[1]) >= 32u) { fast_layout = false; break; }
            m_idx[k] = ushort(ix[1]);
        }
        if (fast_layout) {
            for (uint16_t k = 0; k < 8; ++k) {
                if (!ci.is_valid_element(n_src[k])) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(n_src[k]);
                if (uint(ix[0]) >= 32u) { fast_layout = false; break; }
                n_idx[k] = ushort(ix[0]);
            }
        }
        if (fast_layout) {
            for (uint16_t i = 0; i < 32; ++i) {
                if (!ci.is_valid_element(i)) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(i);
                const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                if (uint(ix[0]) >= 32u || uint(ix[1]) >= 32u ||
                    ushort(ix[1]) != m_idx[mi] || ushort(ix[0]) != n_idx[ni]) {
                    fast_layout = false;
                    break;
                }
            }
        }
    }
    fast_layout = simd_all(fast_layout);

    if (fast_layout) {
        float mix[32];
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32; ++i) mix[i] = 0.0f;

        if (ngrp == 1u) {
            const float sa_l = (r0 + int(lane) < a.rows) ? a.lo_s[ulong(r0 + int(lane))] : 0.0f;
            const float sa[4] = {
                simd_shuffle(sa_l, m_idx[0]), simd_shuffle(sa_l, m_idx[1]),
                simd_shuffle(sa_l, m_idx[2]), simd_shuffle(sa_l, m_idx[3])
            };
            auto mA = tLo.slice(0, r0);
            for (int s = 0; s < 4; ++s) {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                    a.w_up_i8 + ulong(s) * stream_w_elems,
                    dextents<int32_t, 2>(a.hc_lr, a.n_embd));
                const float sw_l = (c0 + int(lane) < a.n_embd)
                    ? a.w_up_s[ulong(s) * ne + ulong(c0 + int(lane))] : 0.0f;
                auto mB = tW_s.slice(0, c0);
                op.run(mA, mB, ci);
                const float sw[8] = {
                    simd_shuffle(sw_l, n_idx[0]), simd_shuffle(sw_l, n_idx[1]),
                    simd_shuffle(sw_l, n_idx[2]), simd_shuffle(sw_l, n_idx[3]),
                    simd_shuffle(sw_l, n_idx[4]), simd_shuffle(sw_l, n_idx[5]),
                    simd_shuffle(sw_l, n_idx[6]), simd_shuffle(sw_l, n_idx[7])
                };
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) {
                    const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                    const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                    const int row = r0 + int(m_idx[mi]);
                    const int col = c0 + int(n_idx[ni]);
                    if (row < a.rows && col < a.n_embd) {
                        const float g_val = float(ci[i]) * (sa[mi] * sw[ni]);
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_val, -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[i] = fma(float(a.xn_h[x_idx]), sig, mix[i]);
                    }
                }
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                    a.w_up_i8 + ulong(s) * stream_w_elems,
                    dextents<int32_t, 2>(a.hc_lr, a.n_embd));
                device const float* ws_s = a.w_up_s + ulong(s) * stream_ws_elems;
                float g_acc[32];
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) g_acc[i] = 0.0f;
                for (int k0 = 0, g = 0; k0 < a.hc_lr; k0 += 256, ++g) {
                    const float sa_l = (r0 + int(lane) < a.rows)
                        ? a.lo_s[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                    const float sw_l = (c0 + int(lane) < a.n_embd)
                        ? ws_s[ulong(c0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                    auto mA = tLo.slice(k0, r0);
                    auto mB = tW_s.slice(k0, c0);
                    op.run(mA, mB, ci);
                    const float sa[4] = {
                        simd_shuffle(sa_l, m_idx[0]), simd_shuffle(sa_l, m_idx[1]),
                        simd_shuffle(sa_l, m_idx[2]), simd_shuffle(sa_l, m_idx[3])
                    };
                    const float sw[8] = {
                        simd_shuffle(sw_l, n_idx[0]), simd_shuffle(sw_l, n_idx[1]),
                        simd_shuffle(sw_l, n_idx[2]), simd_shuffle(sw_l, n_idx[3]),
                        simd_shuffle(sw_l, n_idx[4]), simd_shuffle(sw_l, n_idx[5]),
                        simd_shuffle(sw_l, n_idx[6]), simd_shuffle(sw_l, n_idx[7])
                    };
#pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < 32; ++i) {
                        const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                        const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                        g_acc[i] = fma(float(ci[i]), sa[mi] * sw[ni], g_acc[i]);
                    }
                }
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) {
                    const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                    const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                    const int row = r0 + int(m_idx[mi]);
                    const int col = c0 + int(n_idx[ni]);
                    if (row < a.rows && col < a.n_embd) {
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_acc[i], -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[i] = fma(float(a.xn_h[x_idx]), sig, mix[i]);
                    }
                }
            }
        }

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32; ++i) {
            const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
            const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
            const int row = r0 + int(m_idx[mi]);
            const int col = c0 + int(n_idx[ni]);
            if (row < a.rows && col < a.n_embd) {
                a.out_mixed[ulong(row) * ne + ulong(col)] = 0.25f * mix[i];
            }
        }
        return;
    }

    // Generic non-divergent simd_shuffle fallback for unknown cooperative tensor layouts (chunked by 32 elements).
    const uint16_t cap = ci.get_capacity();
    for (uint16_t base_i = 0; base_i < cap; base_i += 32) {
        const uint16_t chunk = min(uint16_t(32), uint16_t(cap - base_i));
        float mix[32];
        for (uint16_t j = 0; j < chunk; ++j) mix[j] = 0.0f;
        for (int s = 0; s < 4; ++s) {
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                a.w_up_i8 + ulong(s) * stream_w_elems,
                dextents<int32_t, 2>(a.hc_lr, a.n_embd));
            device const float* ws_s = a.w_up_s + ulong(s) * stream_ws_elems;
            float g_acc[32];
            for (uint16_t j = 0; j < chunk; ++j) g_acc[j] = 0.0f;
            for (int k0 = 0, g = 0; k0 < a.hc_lr; k0 += 256, ++g) {
                const float sa_l = (r0 + int(lane) < a.rows)
                    ? a.lo_s[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                const float sw_l = (c0 + int(lane) < a.n_embd)
                    ? ws_s[ulong(c0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                auto mA = tLo.slice(k0, r0);
                auto mB = tW_s.slice(k0, c0);
                op.run(mA, mB, ci);
                for (uint16_t j = 0; j < chunk; ++j) {
                    const uint16_t i = uint16_t(base_i + j);
                    const bool valid = ci.is_valid_element(i);
                    int ix0 = 0, ix1 = 0;
                    if (valid) {
                        const auto ix = ci.get_multidimensional_index(i);
                        ix0 = int(ix[0]);
                        ix1 = int(ix[1]);
                    }
                    const float sa = simd_shuffle(sa_l, ushort(ix1));
                    const float sw = simd_shuffle(sw_l, ushort(ix0));
                    if (valid) g_acc[j] = fma(float(ci[i]), sa * sw, g_acc[j]);
                }
            }
            for (uint16_t j = 0; j < chunk; ++j) {
                const uint16_t i = uint16_t(base_i + j);
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    const int row = r0 + int(ix[1]);
                    const int col = c0 + int(ix[0]);
                    if (row < a.rows && col < a.n_embd) {
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_acc[j], -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[j] = fma(float(a.xn_h[x_idx]), sig, mix[j]);
                    }
                }
            }
        }
        for (uint16_t j = 0; j < chunk; ++j) {
            const uint16_t i = uint16_t(base_i + j);
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                const int row = r0 + int(ix[1]);
                const int col = c0 + int(ix[0]);
                if (row < a.rows && col < a.n_embd) {
                    a.out_mixed[ulong(row) * ne + ulong(col)] = 0.25f * mix[j];
                }
            }
        }
    }
}

// ---- 9. STRATA_METAL_GR_PREFILL_I8_V2=1 (default OFF):
// 4-SG 64x64x256 TGSM-staged INT8 MPP Up-Projection + Sigmoid Gate-Mean V2 (hc_lr == 256).
// Uses 16 KiB TGSM s_gate4[64 * 16], 8-wide uint4 loads of xn_h, and clamped fast::exp2 sigmoid.
// Grid: {ceil(n_embd / 64), ceil(rows / 64), 1}, Threads: 128 (execution_simdgroups<4>).
kernel void poly_a10_gr_up_gate_mean_mpp_i8_v2(constant GrMppUpI8Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               ushort tid [[thread_index_in_threadgroup]]) {
    const int c0 = int(tg.x) * 64;
    const int r0 = int(tg.y) * 64;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    threadgroup int4 s_gate4[64 * 16];  // 16 KiB TGSM (64x64 int32, 16-byte aligned)
    threadgroup int32_t* s_gate = reinterpret_cast<threadgroup int32_t*>(s_gate4);
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tGate(
        s_gate, dextents<int32_t, 2>(64, 64));

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_i8, dextents<int32_t, 2>(256, a.rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_i8, dextents<int32_t, 2>(256, a.n_embd));
    constexpr auto desc = matmul2d_descriptor(64, 64, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint r_loc = uint(tid) >> 3u;   // 0..15
    const uint c8_loc = uint(tid) & 7u;   // 0..7 (8-col chunks = 64 cols)
    const int col = c0 + int(c8_loc) * 8;
    const bool col_valid = (col + 7 < a.n_embd);

    float lo_s_reg[4];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 4; ++ri) {
        const int row = r0 + int(r_loc) + ri * 16;
        lo_s_reg[ri] = (row < a.rows) ? a.lo_s[ulong(row)] : 0.0f;
    }

    float4 mix0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 mix1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const ulong ne = ulong(a.n_embd);
    const ulong stream_w_elems = ne * 256ul;
    constexpr float kNegLog2E = -1.4426950408889634f;

    for (int s = 0; s < 4; ++s) {
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
            a.w_up_i8 + ulong(s) * stream_w_elems,
            dextents<int32_t, 2>(256, a.n_embd));
        auto mB = tW_s.slice(0, c0);
        op.run(mA, mB, ci);
        ci.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col_valid) {
            device const float4* ws4p = reinterpret_cast<device const float4*>(
                a.w_up_s + ulong(s) * ne + ulong(col));
            const float4 ws0 = ws4p[0];
            const float4 ws1 = ws4p[1];
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r_tile = int(r_loc) + ri * 16;
                const int row = r0 + r_tile;
                if (row < a.rows) {
                    const int b4 = r_tile * 16 + int(c8_loc) * 2;
                    const float4 g0 = float4(s_gate4[b4]) * (lo_s_reg[ri] * ws0);
                    const float4 g1 = float4(s_gate4[b4 + 1]) * (lo_s_reg[ri] * ws1);
                    const float4 gc0 = clamp(g0, float4(-80.0f), float4(80.0f));
                    const float4 gc1 = clamp(g1, float4(-80.0f), float4(80.0f));
                    const float4 sig0 = 1.0f / (1.0f + fast::exp2(gc0 * kNegLog2E));
                    const float4 sig1 = 1.0f / (1.0f + fast::exp2(gc1 * kNegLog2E));
                    const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                    const uint4 xraw = *reinterpret_cast<device const uint4*>(a.xn_h + x_idx);
                    const half4 h0 = half4(as_type<half2>(xraw.x), as_type<half2>(xraw.y));
                    const half4 h1 = half4(as_type<half2>(xraw.z), as_type<half2>(xraw.w));
                    mix0[ri] = fma(float4(h0), sig0, mix0[ri]);
                    mix1[ri] = fma(float4(h1), sig1, mix1[ri]);
                }
            }
        }

        if (s < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (col_valid) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < 4; ++ri) {
            const int r_tile = int(r_loc) + ri * 16;
            const int row = r0 + r_tile;
            if (row < a.rows) {
                device float4* dp = reinterpret_cast<device float4*>(
                    a.out_mixed + ulong(row) * ne + ulong(col));
                dp[0] = 0.25f * mix0[ri];
                dp[1] = 0.25f * mix1[ri];
            }
        }
    }
}

// ---- 10. 0-TGSM 64x64 SG=8 FP16 Metal 4 MPP Up-Projection + Sigmoid Gate-Mean (hc_lr == 256) ----
// Zero threadgroup memory and zero threadgroup barriers; bounds-checked slices handle non-64-aligned rows safely.
// Grid: {ceil(n_embd / 64), ceil(rows / 64), 1}, Threads: 256 (execution_simdgroups<8>).
kernel void poly_gr_up_gate_mean_mpp_64x64_sg8_f16(constant GrMppUpArgs& a [[buffer(0)]],
                                                   uint2 tg [[threadgroup_position_in_grid]]) {
    const int d0 = int(tg.x) * 64;
    const int t0 = int(tg.y) * 64;
    if (t0 >= a.rows || d0 >= a.n_embd) return;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo_all(
        a.lo_h, dextents<int32_t, 2>(256, a.rows));
    auto mLo = tLo_all.slice(0, t0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_h, dextents<int32_t, 2>(256, a.n_embd));
    auto mW0 = tW0.slice(0, d0);

    constexpr auto desc = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cGate = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mLo)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mW0)>, float>();
    auto cAcc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mLo)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mW0)>, float>();

    const ulong ne = ulong(a.n_embd);
    const ulong stream_w_elems = ne * 256ul;

    for (int s = 0; s < 4; ++s) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_s(
            a.w_up_h + ulong(s) * stream_w_elems, dextents<int32_t, 2>(256, a.n_embd));
        auto mW_s = tW_s.slice(0, d0);
        op.run(mLo, mW_s, cGate);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                const auto ids = cGate.get_multidimensional_index(i);
                const int d = d0 + int(ids[0]);
                const int t = t0 + int(ids[1]);
                if (t < a.rows && d < a.n_embd) {
                    const float x = float(a.xn_h[(ulong(t) * 4ul + ulong(s)) * ne + ulong(d)]);
                    const float g = 1.0f / (1.0f + exp(-clamp(cGate[i], -80.0f, 80.0f)));
                    cAcc[i] = (s == 0) ? (x * g) : fma(x, g, cAcc[i]);
                } else if (s == 0) {
                    cAcc[i] = 0.0f;
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            const auto ids = cAcc.get_multidimensional_index(i);
            const int d = d0 + int(ids[0]);
            const int t = t0 + int(ids[1]);
            if (t < a.rows && d < a.n_embd) {
                a.out_mixed[ulong(t) * ne + ulong(d)] = cAcc[i] * 0.25f;
            }
        }
    }
}
