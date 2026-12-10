// metal/src/poly/qsa_mpp.metal - Apple10 Metal 4 MPP COOP_K4 batch QSA attention (dim == 256, 1 <= G <= 16).
// 128 threads = 4 simdgroups; grid = (n_kv, rows, 1).
//  - Phase 1 (S = Q K^T): each SG owns 64 dims (2 x TK=32), direct COOP_K4 char4/half4 loads into right-input
//    cooperative tensor `rk` (strata-poly Kvq8 32-value scales: k >> 5). Zero TG staging for K, zero K-loop barriers.
//  - Phase 2 (Online Softmax): all 4 SGs cooperate in full FP32 (simd_max / simd_sum over 64 cells).
//  - Phase 3 (O = fac * O + P * V): reuses freed 16 KB `sp` TGSM as `sv[32][256]` for 100%-coalesced V loads
//    (uint2 Q8_0 / uint4 FP16) into MPP matmul2d<16, 64, 32> FP32 accumulators.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct QsaMppArgs {
    device void* p[10];   // 0:q, 1:k_f16, 2:v_f16, 3:k_codes, 4:k_scales, 5:v_codes, 6:v_scales, 7:sel_ids, 8:sel_count, 9:out
    ulong k_cs;
    ulong v_cs;
    int sel_cap, n_head, n_kv, ring;
    float scale;
    int pad;
};

template <bool IS_Q8>
kernel void q4_qsa_attend_batch_mpp(constant QsaMppArgs& a [[buffer(0)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int QCH = 64;
    threadgroup half sq[16 * 256];             //  8,192 B
    threadgroup uint32_t raw[16384 / 4];       // 16,384 B: sp[4][16*64] fp32 OR sv[32*256] fp16
    threadgroup half p[16 * QCH];              //  2,048 B
    threadgroup int cid[QCH];                  //    256 B
    threadgroup float mrun[16], lsum[16], fac[16]; // 192 B

    threadgroup float* sp = reinterpret_cast<threadgroup float*>(raw);
    threadgroup half* sv = reinterpret_cast<threadgroup half*>(raw);

    const int kvh = int(tg.x);
    const int qi = int(tg.y);
    const int G = a.n_head / a.n_kv;
    const int d0 = int(sg) * 64;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const int n_ids = sel_count[qi];

    device float* o_base = out + (ulong(qi) * ulong(a.n_head) + ulong(kvh * G)) * 256ul;
    if (n_ids <= 0) {
        for (int h = 0; h < G; ++h) {
            o_base[ulong(h) * 256ul + ulong(tid)] = 0.0f;
            o_base[ulong(h) * 256ul + ulong(tid) + 128ul] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(a.n_head) + ulong(kvh * G)) * 256ul;
    for (int h = 0; h < 16; ++h) {
        if (h < G) {
            sq[h * 256 + int(tid)] = half(q_base[ulong(h) * 256ul + ulong(tid)]);
            sq[h * 256 + int(tid) + 128] = half(q_base[ulong(h) * 256ul + ulong(tid) + 128ul]);
        } else {
            sq[h * 256 + int(tid)] = half(0.0h);
            sq[h * 256 + int(tid) + 128] = half(0.0h);
        }
    }
    if (tid < 16u) {
        mrun[tid] = -INFINITY;
        lsum[tid] = 0.0f;
        fac[tid] = 1.0f;
    }

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[3]);
    device const half* k_scales = static_cast<device const half*>(a.p[4]);
    device const char* v_codes = static_cast<device const char*>(a.p[5]);
    device const half* v_scales = static_cast<device const half*>(a.p[6]);
    const ulong k_cs = a.k_cs, k_ss = k_cs >> 5;
    const ulong v_cs = a.v_cs, v_ss = v_cs >> 5;
    const ulong kv_f16_rs = ulong(a.n_kv) * 256ul;

    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sq, dextents<int32_t, 2>(256, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(sv, dextents<int32_t, 2>(256, 32));

    auto tPh0 = tP.template slice<32, 16>(0, 0);
    auto tV0 = tV.template slice<64, 32>(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh0)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;

    auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
    auto tQ0 = tQ.template slice<32, 16>(0, 0);
    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ0)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>;
    auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c0 = 0; c0 < n_ids; c0 += QCH) {
        const int nc = min(QCH, n_ids - c0);
        if (tid < uint(QCH)) {
            int cell = (int(tid) < nc) ? sel_ids[ulong(qi) * ulong(a.sel_cap) + ulong(c0 + int(tid))] : -1;
            if (cell >= 0 && a.ring > 0) cell %= a.ring;
            cid[tid] = cell;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: S[16 x 64] partial over this SG's 64 dims via COOP_K4 direct K dequant.
        for (uint16_t i = 0; i < s.get_capacity(); ++i)
            if (s.is_valid_element(i)) s[i] = 0.0f;
        for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
            const uint16_t cap = rk.get_capacity();
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int k = k0 + ix[0], c = ix[1], cell = cid[c];
                half4 w = half4(0.0h);
                if (cell >= 0) {
                    if (IS_Q8) {
                        const ulong off = ulong(cell) * k_cs + ulong(kvh) * 256ul + ulong(k);
                        const char4 q4 = *reinterpret_cast<device const char4*>(k_codes + off);
                        const float sc = float(k_scales[ulong(cell) * k_ss + ulong(kvh) * 8ul + ulong(k >> 5)]);
                        w = half4(float4(q4) * sc);
                    } else {
                        const ulong off = ulong(cell) * kv_f16_rs + ulong(kvh) * 256ul + ulong(k);
                        w = *reinterpret_cast<device const half4*>(k_f16 + off);
                    }
                }
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            auto tA = tQ.template slice<32, 16>(k0, 0);
            opS.run(tA, rk, s);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp + int(sg) * 16 * QCH, dextents<int32_t, 2>(QCH, 16));
        s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: All-4-SG FP32 online softmax (each SG handles 4 heads, 32 lanes x 2 cells = 64 cells).
        threadgroup const float* sp0 = sp;
        threadgroup const float* sp1 = sp + 16 * QCH;
        threadgroup const float* sp2 = sp + 32 * QCH;
        threadgroup const float* sp3 = sp + 48 * QCH;
        for (int hh = 0; hh < 4; ++hh) {
            const int h = int(sg) + hh * 4;
            if (h < G) {
                const int q0 = h * QCH + int(lane);
                const int q1 = q0 + 32;
                const bool v0 = (int(lane) < nc) && (cid[lane] >= 0);
                const bool v1 = (int(lane) + 32 < nc) && (cid[lane + 32] >= 0);
                const float s0 = v0 ? (((sp0[q0] + sp1[q0]) + (sp2[q0] + sp3[q0])) * a.scale) : -INFINITY;
                const float s1 = v1 ? (((sp0[q1] + sp1[q1]) + (sp2[q1] + sp3[q1])) * a.scale) : -INFINITY;
                const float m_chunk = simd_max(max(s0, s1));
                float alpha = 1.0f, w0 = 0.0f, w1 = 0.0f;
                if (m_chunk != -INFINITY) {
                    const float m_old = mrun[h];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w0 = v0 ? exp(s0 - m_new) : 0.0f;
                    w1 = v1 ? exp(s1 - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        mrun[h] = m_new;
                        lsum[h] = fma(lsum[h], alpha, l_chunk);
                    }
                }
                p[q0] = half(w0);
                p[q1] = half(w1);
                if (lane == 0u) fac[h] = alpha;
            } else {
                p[h * QCH + int(lane)] = half(0.0h);
                p[h * QCH + int(lane) + 32] = half(0.0h);
                if (lane == 0u) fac[h] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: O = fac * O + P * V in FP32, reusing `raw` as coalesced sv[32][256].
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int sub = 0; sub < QCH; sub += 32) {
            if (sub >= nc) break;
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const int c_loc = int(sg) * 8 + r;
                const int cell = cid[sub + c_loc];
                threadgroup half* dst = sv + c_loc * 256 + int(lane) * 8;
                if (cell >= 0) {
                    const ulong col = ulong(kvh) * 256ul + ulong(lane) * 8ul;
                    if (IS_Q8) {
                        const uint2 q8 = *reinterpret_cast<device const uint2*>(v_codes + ulong(cell) * v_cs + col);
                        const float sc = float(v_scales[ulong(cell) * v_ss + ulong(kvh) * 8ul + ulong(lane >> 2u)]);
                        *reinterpret_cast<threadgroup half4*>(dst) = half4(float4(as_type<char4>(q8.x)) * sc);
                        *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(float4(as_type<char4>(q8.y)) * sc);
                    } else {
                        *reinterpret_cast<threadgroup uint4*>(dst) =
                            *reinterpret_cast<device const uint4*>(v_f16 + ulong(cell) * kv_f16_rs + col);
                    }
                } else {
                    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tPh = tP.template slice<32, 16>(sub, 0);
            auto tVsg = tV.template slice<64, 32>(d0, 0);
            opO.run(tPh, tVsg, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i))
                tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }

    // Phase 4: FP32 normalize and store output.
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int h = ix[1], d = d0 + ix[0];
            if (h < G) {
                const float ls = lsum[h];
                o_base[ulong(h) * 256ul + ulong(d)] = ls > 0.0f ? (tot[i] / ls) : 0.0f;
            }
        }
    }
}

template [[host_name("q4_qsa_attend_batch_mpp_f16")]] kernel decltype(q4_qsa_attend_batch_mpp<false>) q4_qsa_attend_batch_mpp<false>;
template [[host_name("q4_qsa_attend_batch_mpp_q8")]] kernel decltype(q4_qsa_attend_batch_mpp<true>) q4_qsa_attend_batch_mpp<true>;
