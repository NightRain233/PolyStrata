// metal/src/poly/gr_a10_sk2_4sg.metal - Apple10 Metal 4 atomic-free Split-K=2 (K_SG=8) GR Down+Inject
// and 4-SG aliased-TGSM GR Up for TileQ8_0_K8 weights (opt-in STRATA_METAL_GR_A10_SK2_4SG=1, default OFF).
//   - Compiled lazily into its own library "poly_gr_a10_sk2_4sg" ONLY when enabled (0 compile cost when OFF).
//   - poly_a10_gr_down_inj_sk2_ksg8_k8: Grid {hc_lr/16 + has_inj, 2, 1}, Threads 256 (K_SG=8), 8 KiB TGSM.
//     Software-pipelined matmul2d<16, 16, 32> over TileQ8_0_K8 (hc_dim % 2048 == 0, 16 splits),
//     zero atomics, writes FP32 partials [2, rows, hc_lr] + optional [2, rows, hc] into down_part.
//   - poly_a10_gr_up_v5_reduce_sk2_4sg_k8: Grid {ceil(n_embd/16), 1, 1}, Threads 128 (4 SGs = 1 SG/stream),
//     8 KiB aliased TGSM (s_lo[16*256] half -> gate[4][256] float after barrier), 0 inner-loop barriers,
//     inline TG-0 2-way inject reduction, exact SiLU + 4-stream gated mean -> out_mixed (+ optional out_xh).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Clamped sigmoid safe under MTL::MathModeFast (exp(80) stays finite in FP32); matches gr_a10.metal.
static inline float4 gr_a10_sk2_fast_sig4(float4 x) {
    return 1.0f / (1.0f + exp(clamp(-x, float4(-80.0f), float4(80.0f))));
}

struct GrA10DownSk2Args {
    device const uchar* w_down;
    device const uchar* w_inj;   // nullptr -> contiguous at w_down + hc_lr * row_bytes
    device half* xn_h;           // [rows, hc_dim]
    device float* down_part;     // [2, rows, hc_lr] + optional [2, rows, hc]
    ulong row_bytes;
    int hc_dim;
    int hc_lr;
    int hc;
    int rows;
    int has_inj;
    int pad;
};
static_assert(sizeof(GrA10DownSk2Args) == 64, "GrA10DownSk2Args size mismatch");

struct GrA10UpReduceSk2Args {
    device const uchar* w_up;        // [4, n_embd, hc_lr] TileQ8_0_K8
    device const float* down_part;   // [2, rows, hc_lr] + optional [2, rows, hc]
    device const half* xn_h;         // [rows, 4, n_embd]
    device float* out_mixed;         // [rows, n_embd]
    device half* out_xh;             // nullable [rows, n_embd]
    device float* out_inj;           // nullable [rows, hc]
    ulong row_bytes;
    int n_embd;
    int hc_lr;
    int hc;
    int rows;
};
static_assert(sizeof(GrA10UpReduceSk2Args) == 72, "GrA10UpReduceSk2Args size mismatch");

union GrA10DownSk2RedTgsm {
    float f[8][256];
    float4 f4[8][64];
};
static_assert(sizeof(GrA10DownSk2RedTgsm) == 8192, "GrA10DownSk2RedTgsm must be 8 KiB");

union GrA10UpSk2Tgsm {
    half lo[16 * 256];
    half4 lo4[16 * 64];
    float gate[4][256];
    float4 align16;
};
static_assert(sizeof(GrA10UpSk2Tgsm) == 8192, "GrA10UpSk2Tgsm must be 8 KiB");

// ---- Atomic-Free Split-K (SK=2, K_SG=8) TileQ8_0_K8 GR Down (+Inject) -> L2-hot FP32 down_part ----
// Grid: {hc_lr / 16 + has_inj, 2, 1} (34 TGs for hc_lr=256 with inject), Threads: 256 (K_SG=8).
// Requires (hc_dim % 2048) == 0, (hc_lr % 16) == 0, rows in [1, 16].
kernel void poly_a10_gr_down_inj_sk2_ksg8_k8(constant GrA10DownSk2Args& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 8;
    const int hc_lr = a.hc_lr;
    const int lr_tiles = hc_lr >> 4;
    const bool is_inj = (int(tg.x) >= lr_tiles);
    if (is_inj && (a.has_inj == 0 || int(tg.x) > lr_tiles)) return;

    const int rows = a.rows;
    if (rows <= 0 || rows > 16 || int(tg.y) >= 2) return;

    const int hc_dim = a.hc_dim;
    const int hc = a.hc;
    const ulong row_bytes = a.row_bytes;

    // 2 * K_SG = 16 splits over hc_dim / 64 pairs; hc_dim % 2048 == 0 => pairs_per_split = hc_dim >> 10 >= 2.
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int pairs_per_split = hc_dim >> 10;
    const int p_start = split_id * pairs_per_split;
    const int p_end = p_start + pairs_per_split;

    device const uchar* w_base = is_inj
                                     ? ((a.w_inj != nullptr) ? a.w_inj
                                                             : (a.w_down + ulong(hc_lr) * row_bytes))
                                     : a.w_down;
    const int n0 = is_inj ? 0 : (int(tg.x) * 16);
    const int cur_no = is_inj ? hc : hc_lr;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.xn_h, dextents<int32_t, 2>(hc_dim, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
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

#define GR_A10_SK2_DOWN_PIPE_RUN(FULL_TILE) \
        { \
            constexpr bool kFull = (FULL_TILE); \
            if (p_start < p_end) { \
                const int sb0 = p_start >> 2; \
                const uint p0 = uint(p_start & 3); \
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb0) * 272ul); \
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb0) * 272ul); \
                uint4 u0 = uint4(0u), u1 = uint4(0u); \
                half2 d0 = half2(0.0h), d1 = half2(0.0h); \
                if constexpr (kFull) { \
                    u0 = t0[4u * p0 + q0]; \
                    u1 = t1[4u * p0 + q1]; \
                    d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; \
                    d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; \
                } else { \
                    if (v0) { \
                        u0 = t0[4u * p0 + q0]; \
                        d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; \
                    } \
                    if (v1) { \
                        u1 = t1[4u * p0 + q1]; \
                        d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; \
                    } \
                } \
                for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                    uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                    half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                    const int p_nxt = p_abs + 1; \
                    if (p_nxt < p_end) { \
                        const int sb_n = p_nxt >> 2; \
                        const uint pn = uint(p_nxt & 3); \
                        device const uint4* t0_n = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb_n) * 272ul); \
                        device const uint4* t1_n = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb_n) * 272ul); \
                        if constexpr (kFull) { \
                            u0_n = t0_n[4u * pn + q0]; \
                            u1_n = t1_n[4u * pn + q1]; \
                            d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; \
                            d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; \
                        } else { \
                            if (v0) { \
                                u0_n = t0_n[4u * pn + q0]; \
                                d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; \
                            } \
                            if (v1) { \
                                u1_n = t1_n[4u * pn + q1]; \
                                d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; \
                            } \
                        } \
                    } \
                    { \
                        const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                        const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                        const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                        const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        auto mA = tX.slice(p_abs << 6, 0); \
                        op.run(mA, rw, acc); \
                    } \
                    { \
                        const half4 w0a = half4(as_type<char4>(u0.z)) * d0.y; \
                        const half4 w0b = half4(as_type<char4>(u0.w)) * d0.y; \
                        const half4 w1a = half4(as_type<char4>(u1.z)) * d1.y; \
                        const half4 w1b = half4(as_type<char4>(u1.w)) * d1.y; \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        auto mA = tX.slice((p_abs << 6) + 32, 0); \
                        op.run(mA, rw, acc); \
                    } \
                    u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
                } \
            } \
        }

        if (!is_inj) { GR_A10_SK2_DOWN_PIPE_RUN(true) }
        else         { GR_A10_SK2_DOWN_PIPE_RUN(false) }
#undef GR_A10_SK2_DOWN_PIPE_RUN
    } else {
        const int b_start = p_start << 1;
        const int b_end = p_end << 1;
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) {
                    const int sb = blk >> 3;
                    const uint p = uint(blk & 7) >> 1u;
                    const uint odd = uint(blk) & 1u;
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_base + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup GrA10DownSk2RedTgsm red;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red.f[sg], dextents<int32_t, 2>(16, 16));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const ulong split_lo_floats = ulong(rows) * ulong(hc_lr);

    if (!is_inj) {
        const int tot4 = rows * 4;
        if (tid < tot4) {
            const int r = tid >> 2;
            const int f4 = tid & 3;
            const float4 s0 = (red.f4[0][tid] + red.f4[1][tid]) +
                              (red.f4[2][tid] + red.f4[3][tid]);
            const float4 s1 = (red.f4[4][tid] + red.f4[5][tid]) +
                              (red.f4[6][tid] + red.f4[7][tid]);
            const ulong dst_f4 = (ulong(tg.y) * split_lo_floats + ulong(r) * ulong(hc_lr) + ulong(n0)) >> 2ul;
            reinterpret_cast<device float4*>(a.down_part)[dst_f4 + ulong(f4)] = s0 + s1;
        }
    } else {
        const int tot_inj = rows * hc;
        if (tid < tot_inj) {
            const int r = tid / hc;
            const int h = tid - r * hc;
            const int it = r * 16 + h;
            const float s0 = (red.f[0][it] + red.f[1][it]) +
                             (red.f[2][it] + red.f[3][it]);
            const float s1 = (red.f[4][it] + red.f[5][it]) +
                             (red.f[6][it] + red.f[7][it]);
            const ulong inj_base = 2ul * split_lo_floats + ulong(tg.y) * ulong(tot_inj);
            a.down_part[inj_base + ulong(tid)] = s0 + s1;
        }
    }
}

// ---- Prologue-Fused Split-K (SK=2) Reduction + 4-SG Aliased-TGSM TileQ8_0_K8 GR Up + Gate Mean ----
// Grid: {ceil(n_embd / 16), 1, 1} (128 TGs for n_embd=2048), Threads: 128 (4 SGs = 1 SG per stream).
// Requires hc_lr == 256, hc == 4, rows in [1, 16]. Uses 8 KiB aliased TGSM (s_lo -> gate[4][256]).
kernel void poly_a10_gr_up_v5_reduce_sk2_4sg_k8(constant GrA10UpReduceSk2Args& a [[buffer(0)]],
                                                uint tg [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg) * 16;
    const int rows = a.rows;
    if (c0 >= n_embd || a.hc != 4 || a.hc_lr != 256 || rows <= 0 || rows > 16) return;

    const int hc = a.hc;
    const ulong row_bytes = a.row_bytes;
    const int s = int(sg);
    const int tid = int(sg) * 32 + int(lane);

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    threadgroup GrA10UpSk2Tgsm tgsm;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo(
        tgsm.lo, dextents<int32_t, 2>(256, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tLo.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    const uint16_t half_cap = rw.get_capacity() / 2;
    uint q0 = 0u, q1 = 0u;
    bool v0 = false, v1 = false;
    device const uint4* t0 = nullptr;
    device const uint4* t1 = nullptr;
    uint4 u0_0 = uint4(0u), u1_0 = uint4(0u);
    half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h);
    half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h);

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
        // Pre-issue DRAM-cold w_up pair 0 + all 8 scales before L2-hot down_part prologue reduction.
        if (v0) {
            u0_0 = t0[q0];
            d0_lo = reinterpret_cast<device const half4*>(t0 + 16)[0];
            d0_hi = reinterpret_cast<device const half4*>(t0 + 16)[1];
        }
        if (v1) {
            u1_0 = t1[q1];
            d1_lo = reinterpret_cast<device const half4*>(t1 + 16)[0];
            d1_hi = reinterpret_cast<device const half4*>(t1 + 16)[1];
        }
    }

    // Inline TG-0 2-way reduction of L2-hot inject partials -> FP32 out_inj[rows, hc].
    if (tg == 0u && a.out_inj != nullptr) {
        const int tot_inj = rows * hc;
        if (tid < tot_inj) {
            device const float* part_inj = a.down_part + 2ul * ulong(rows) * 256ul;
            const ulong inj_stride = ulong(tot_inj);
            const ulong u_tid = ulong(tid);
            a.out_inj[u_tid] = part_inj[u_tid] + part_inj[inj_stride + u_tid];
        }
    }

    // Cooperative 2-way reduction of L2-hot down_part -> *0.25f -> SiLU -> FP16 clamp -> tgsm.lo4.
    const ulong split_lo_f4 = ulong(rows) * 64ul;
    device const float4* part_lo4 = reinterpret_cast<device const float4*>(a.down_part);
    const int valid4 = rows * 64;
    for (int idx4 = tid; idx4 < 1024; idx4 += 128) {
        if (idx4 < valid4) {
            const ulong u_idx = ulong(idx4);
            const float4 v4 = (part_lo4[u_idx] + part_lo4[split_lo_f4 + u_idx]) * 0.25f;
            const float4 silu4 = v4 * gr_a10_sk2_fast_sig4(v4);
            tgsm.lo4[idx4] = half4(clamp(silu4, float4(-65504.0f), float4(65504.0f)));
        } else {
            tgsm.lo4[idx4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (half_cap == 8) {
#define GR_A10_SK2_UP_RUN_PAIR(U0, U1, D0X, D0Y, D1X, D1Y, K_BASE) \
        { \
            const half4 w0a = half4(as_type<char4>((U0).x)) * (D0X); \
            const half4 w0b = half4(as_type<char4>((U0).y)) * (D0X); \
            const half4 w1a = half4(as_type<char4>((U1).x)) * (D1X); \
            const half4 w1b = half4(as_type<char4>((U1).y)) * (D1X); \
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            auto mA = tLo.slice((K_BASE), 0); \
            op.run(mA, rw, acc); \
        } \
        { \
            const half4 w0a = half4(as_type<char4>((U0).z)) * (D0Y); \
            const half4 w0b = half4(as_type<char4>((U0).w)) * (D0Y); \
            const half4 w1a = half4(as_type<char4>((U1).z)) * (D1Y); \
            const half4 w1b = half4(as_type<char4>((U1).w)) * (D1Y); \
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            auto mA = tLo.slice((K_BASE) + 32, 0); \
            op.run(mA, rw, acc); \
        }

        const uint4 u0_1 = v0 ? t0[4u + q0] : uint4(0u);
        const uint4 u1_1 = v1 ? t1[4u + q1] : uint4(0u);
        GR_A10_SK2_UP_RUN_PAIR(u0_0, u1_0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y, 0)

        const uint4 u0_2 = v0 ? t0[8u + q0] : uint4(0u);
        const uint4 u1_2 = v1 ? t1[8u + q1] : uint4(0u);
        GR_A10_SK2_UP_RUN_PAIR(u0_1, u1_1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w, 64)

        const uint4 u0_3 = v0 ? t0[12u + q0] : uint4(0u);
        const uint4 u1_3 = v1 ? t1[12u + q1] : uint4(0u);
        GR_A10_SK2_UP_RUN_PAIR(u0_2, u1_2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y, 128)

        GR_A10_SK2_UP_RUN_PAIR(u0_3, u1_3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w, 192)
#undef GR_A10_SK2_UP_RUN_PAIR
    } else {
        for (int blk = 0; blk < 8; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = c0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_embd) {
                    const uint p = uint(blk & 7) >> 1u;
                    const uint odd = uint(blk) & 1u;
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_stream + ulong(n_col) * row_bytes);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tLo.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    // All 4 SGs must finish reading tgsm.lo before aliasing tgsm.gate.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        tgsm.gate[s], dextents<int32_t, 2>(16, 16));
    acc.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = rows * 16;
    for (int it = tid; it < tot_el; it += 128) {
        const int t_loc = it >> 4;
        const int f = it & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(
                tgsm.gate[0][it],
                tgsm.gate[1][it],
                tgsm.gate[2][it],
                tgsm.gate[3][it]);
            const float4 sig_vec = gr_a10_sk2_fast_sig4(g_vec);
            const ulong ne = ulong(n_embd);
            const ulong base = ulong(t_loc) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(
                float(a.xn_h[base]),
                float(a.xn_h[base + ne]),
                float(a.xn_h[base + 2ul * ne]),
                float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(t_loc) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) {
                a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}
