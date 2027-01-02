// tools/vision/own/vit_metal_a10_fast.metal - Apple10 (Metal 4) standalone fast paths for the ViT tower:
//   - vm_flash_attn_72_v2 / vm_flash_attn_72_v2_f16out: zero-TG-barrier HD=72 MPP FlashAttention (4 SGs x 16 Q rows,
//     L2-direct device K/V, pre-scaled Q*log2(e), single tot accumulator, safe exp2, full fast path + rescale skip).
//   - vm_gemm_f16_64x128: matmul2d<64, 128, dynamic, false, true, false> half-in/float-out (FP32 accumulate & output,
//     preventing half intermediate overflow on d_y).
//   - vm_dequant_q8_0_f16_t4: 4-thread-per-block vectorized Q8_0 -> F16 dequant (unaligned-safe, matches vk_dequant_q8_0_f16 bit-for-bit).
//
// Designed to compile both standalone and concatenated after vit_metal_mpp.metal inside the single Metal 4 library
// (all helper types/functions live in namespace vit_a10; all kernel entry points start with vm_).
// Gated strictly on Apple10 && Metal 4 && !STRATA_METAL_AUTOTUNE=0 in vit_metal.mm.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace vit_a10 {

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { uint rows, in, out, ldx, ldw, ldy; ulong sx, sw, sy; };
struct ViTFlashArgs { int N, D, H, HD; };
struct DequantQ8Args { ulong n_blocks; };

template <typename OutT> inline OutT store_out(float v);
template <> inline float store_out<float>(float v) { return v; }
template <> inline half store_out<half>(float v) {
    // Preserve NaN while clamping ±Inf / >65504 rounding overshoot (e.g. sum(half(w))/sum(w) > 1 when V=±65504).
    return half(v > 65504.0f ? 65504.0f : (v < -65504.0f ? -65504.0f : v));
}

template <typename OutT>
inline void flash_attn_72_v2_impl(device const half* Q, device const half* K, device const half* V,
                                  device OutT* out, constant ViTFlashArgs& a,
                                  uint2 tg, ushort sg, ushort lane,
                                  threadgroup half* qs_sg,
                                  threadgroup float* sp_f_sg,
                                  threadgroup float* mrun_sg,
                                  threadgroup float* lsum_sg,
                                  threadgroup float* fac_sg) {
    constexpr int kNSG = 4;
    constexpr int kQB = 16;
    constexpr int kKC = 64;
    constexpr int kHD = 72;
    constexpr int kHDP = 80;
    constexpr int kHD4 = kHD >> 2;  // 18
    constexpr float kLog2E = 1.4426950408889634f;

    const int h = int(tg.y);
    const int t0 = int(tg.x) * (kNSG * kQB) + int(sg) * kQB;
    const int n_sg = min(kQB, max(0, a.N - t0));
    if (n_sg <= 0) return;  // Safe: zero cross-SG barriers in this kernel.

    const int col = h * kHD;
    for (int r = 0; r < kQB; ++r) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(qs_sg + r * kHD);
        if (int(lane) < kHD4) {
            if (r < n_sg) {
                const half4 qv = reinterpret_cast<device const half4*>(
                    Q + ulong(t0 + r) * ulong(a.D) + ulong(col))[lane];
                dst[lane] = half4(float4(qv) * kLog2E);
            } else {
                dst[lane] = half4(0.0h);
            }
        }
    }
    if (lane < kQB) {
        mrun_sg[lane] = -INFINITY;
        lsum_sg[lane] = 0.0f;
        fac_sg[lane] = 1.0f;
    }

    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_f_sg);

    constexpr auto dS = matmul2d_descriptor(kQB, kKC, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(kQB, kHDP, kKC, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs_sg, dextents<int32_t, 2>(kHD, kQB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sp_h, dextents<int32_t, 2>(kKC, kQB));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        const_cast<device half*>(K + col), dextents<int32_t, 2>(kHD, a.N), array<int32_t, 2>{1, a.D});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(
        const_cast<device half*>(V + col), dextents<int32_t, 2>(kHD, a.N), array<int32_t, 2>{1, a.D});

    auto rk0 = tK.slice(0, 0);
    auto s = opS.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rk0)>, float>();

    auto rv0 = tV.slice(0, 0);
    auto tot = opO.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rv0)>, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int c0 = 0; c0 < a.N; c0 += kKC) {
        const int nc = min(kKC, a.N - c0);
        const bool full = (nc == kKC);
        auto rk = tK.slice(0, c0);
        opS.run(tQ, rk, s);

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp_f_sg, dextents<int32_t, 2>(kKC, kQB));
        s.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        half w0_r[kQB], w1_r[kQB];
        bool any_changed = false;
        if (full) {
#pragma clang loop unroll(full)
            for (int r = 0; r < kQB; ++r) {
                float w0 = 0.0f, w1 = 0.0f, f = 1.0f;
                if (r < n_sg) {
                    const float s0 = sp_f_sg[r * kKC + int(lane)];
                    const float s1 = sp_f_sg[r * kKC + int(lane) + 32];
                    const float mc = simd_max(max(s0, s1));
                    if (mc != -INFINITY) {
                        const float m0 = mrun_sg[r];
                        const float mn = max(m0, mc);
                        const bool ch = (mn != m0);
                        any_changed = any_changed || ch;
                        if (ch) f = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        w0 = exp2(s0 - mn);
                        w1 = exp2(s1 - mn);
                        const float lc = simd_sum(w0 + w1);
                        if (lane == 0u) {
                            mrun_sg[r] = mn;
                            lsum_sg[r] = fma(lsum_sg[r], f, lc);
                        }
                    }
                }
                w0_r[r] = half(w0);
                w1_r[r] = half(w1);
                if (lane == 0u) fac_sg[r] = f;
            }
        } else {
#pragma clang loop unroll(full)
            for (int r = 0; r < kQB; ++r) {
                float w0 = 0.0f, w1 = 0.0f, f = 1.0f;
                if (r < n_sg) {
                    const bool v0 = int(lane) < nc;
                    const bool v1 = int(lane) + 32 < nc;
                    const float s0 = v0 ? sp_f_sg[r * kKC + int(lane)] : -INFINITY;
                    const float s1 = v1 ? sp_f_sg[r * kKC + int(lane) + 32] : -INFINITY;
                    const float mc = simd_max(max(s0, s1));
                    if (mc != -INFINITY) {
                        const float m0 = mrun_sg[r];
                        const float mn = max(m0, mc);
                        const bool ch = (mn != m0);
                        any_changed = any_changed || ch;
                        if (ch) f = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        w0 = v0 ? exp2(s0 - mn) : 0.0f;
                        w1 = v1 ? exp2(s1 - mn) : 0.0f;
                        const float lc = simd_sum(w0 + w1);
                        if (lane == 0u) {
                            mrun_sg[r] = mn;
                            lsum_sg[r] = fma(lsum_sg[r], f, lc);
                        }
                    }
                }
                w0_r[r] = half(w0);
                w1_r[r] = half(w1);
                if (lane == 0u) fac_sg[r] = f;
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int r = 0; r < kQB; ++r) {
            sp_h[r * kKC + int(lane)] = w0_r[r];
            sp_h[r * kKC + int(lane) + 32] = w1_r[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (any_changed) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    const int rr = tot.get_multidimensional_index(i)[1];
                    tot[i] *= fac_sg[rr];
                }
            }
        }

        auto rv = tV.slice(0, c0);
        opO.run(tP, rv, tot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = ix[1], dd = ix[0];
            if (rr < n_sg && dd < kHD) {
                const float l = lsum_sg[rr];
                const float v = l > 0.0f ? (tot[i] / l) : 0.0f;
                out[ulong(t0 + rr) * ulong(a.D) + ulong(col + dd)] = store_out<OutT>(v);
            }
        }
    }
}

}  // namespace vit_a10

// Dedicated Apple10 HD=72 FlashAttention v2 (FP32 output drop-in for vm_flash_attn_72_q64).
// Requires scaled Q, a.HD == 72, and (a.D & 3) == 0. Grid (ceil(N / 64), H, 1), 128 threads.
kernel void vm_flash_attn_72_v2(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                                device const half* V [[buffer(2)]], device float* out [[buffer(3)]],
                                constant vit_a10::ViTFlashArgs& a [[buffer(15)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half qs[4][16 * 72];
    threadgroup float sp_f[4][16 * 64];
    threadgroup float mrun[4][16];
    threadgroup float lsum[4][16];
    threadgroup float fac[4][16];
    vit_a10::flash_attn_72_v2_impl<float>(Q, K, V, out, a, tg, sg, lane, qs[sg], sp_f[sg], mrun[sg], lsum[sg], fac[sg]);
}

// Dedicated Apple10 HD=72 FlashAttention v2 (FP16 direct output -> o-proj input buffer, clamped to [-65504, 65504]).
// Requires scaled Q, a.HD == 72, and (a.D & 3) == 0. Grid (ceil(N / 64), H, 1), 128 threads.
kernel void vm_flash_attn_72_v2_f16out(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                                       device const half* V [[buffer(2)]], device half* out [[buffer(3)]],
                                       constant vit_a10::ViTFlashArgs& a [[buffer(15)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half qs[4][16 * 72];
    threadgroup float sp_f[4][16 * 64];
    threadgroup float mrun[4][16];
    threadgroup float lsum[4][16];
    threadgroup float fac[4][16];
    vit_a10::flash_attn_72_v2_impl<half>(Q, K, V, out, a, tg, sg, lane, qs[sg], sp_f[sg], mrun[sg], lsum[sg], fac[sg]);
}

// Apple10 fast GEMM: <64, 128, 4, half, false, float> (FP32 accumulate & output).
// Grid (ceil(out / 128), ceil(rows / 64), batch), 128 threads.
kernel void vm_gemm_f16_64x128(device const half* X0 [[buffer(0)]], device const half* W0 [[buffer(1)]],
                               device float* Y0 [[buffer(2)]], constant vit_a10::GemmArgs& a [[buffer(15)]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
    using namespace metal;
    using namespace mpp::tensor_ops;
    using E2 = dextents<int32_t, 2>;
    constexpr int TM = 64, TN = 128, SG = 4;
    const int M = int(a.rows), N = int(a.out), K = int(a.in);
    device half* X = const_cast<device half*>(X0 + a.sx * tg.z);
    device half* W = const_cast<device half*>(W0 + a.sw * tg.z);
    device float* Y = Y0 + a.sy * tg.z;
    tensor<device half, E2, tensor_inline> tA(X, E2(K, M), array<int32_t, 2>{1, int(a.ldx)});
    tensor<device half, E2, tensor_inline> tB(W, E2(K, N), array<int32_t, 2>{1, int(a.ldw)});
    tensor<device float, E2, tensor_inline> tY(Y, E2(N, M), array<int32_t, 2>{1, int(a.ldy)});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}

// Vectorized Q8_0 -> F16 dequant (4 threads/block, 8 elements/thread).
// Matches vk_dequant_q8_0_f16 rounding bit-for-bit; unaligned-safe byte reads on 34-byte Q8_0 blocks.
// Grid (ceil(n_blocks * 4 / 256), 1, 1), 256 threads.
kernel void vm_dequant_q8_0_f16_t4(const device uchar* src [[buffer(0)]], device half* dst [[buffer(1)]],
                                   constant vit_a10::DequantQ8Args& a [[buffer(15)]],
                                   uint gid [[thread_position_in_grid]]) {
    using namespace metal;
    const ulong b = ulong(gid) >> 2ul;
    if (b >= a.n_blocks) return;
    const uint q_idx = gid & 3u;
    const device uchar* bp = src + b * 34ul;
    const ushort d_bits = ushort(bp[0]) | (ushort(bp[1]) << 8u);
    const float d = float(as_type<half>(d_bits));
    const device char* qp = reinterpret_cast<const device char*>(bp + 2u + q_idx * 8u);
    const float4 c0 = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
    const float4 c1 = float4(float(qp[4]), float(qp[5]), float(qp[6]), float(qp[7]));
    device half4* out4 = reinterpret_cast<device half4*>(dst + b * 32ul + ulong(q_idx * 8u));
    out4[0] = half4(c0 * d);
    out4[1] = half4(c1 * d);
}
