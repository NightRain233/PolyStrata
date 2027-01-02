// Pure Metal 3 (MSL 3.1) matrix-unit kernels for strata-poly: simdgroup_half8x8 and simdgroup_float8x8
// GEMM, standalone FP16 dequantization, and fused quantized dequant + GEMM for Apple7-Apple10 GPUs on
// macOS versions without Metal 4 MetalPerformancePrimitives.
// Prepended by quantized.cpp's block_source() (metal_stdlib + strata-quant-common.h + dequant.metal).

struct MmArgs {
    device void* p[7];   // weights (or null when p[6] is a pointer table), x (fp16), y (fp32), ids, bounds, from, at
    ulong stride;        // bytes from one matrix to the next
    ulong row_bytes;     // bytes of one matrix row
    ulong ld;            // floats from one row of y to the next
    int ni, no, total;   // a row's values, the matrices' rows, the call's rows
};

struct GemmArgs {
    device void* p[3];   // A (m x k), B (n x k), Y (m x n float)
    int m, n, k, pad;
};

// Strided FP16 N-slice + M-chunk GEMM (STRATA_METAL_FP16_SLICE_GEMM):
// reads A[m_off..m_off+m, 0..k] (stride k), B[0..n, 0..k] (dequantized slice in dq_store, stride k),
// and writes Y[m_off..m_off+m, n_off..n_off+n] (stride ld_y).
struct GemmSliceArgs {
    device void* p[3];   // A, B_slice, Y
    int m, n, k, ld_y, m_off, n_off;
};
static_assert(sizeof(GemmSliceArgs) == 48, "GemmSliceArgs size mismatch");

// ---- 1. Standalone quantized -> FP16 matrix dequantization (poly_dq_m3_<type>) -----------------------------------

template<typename Block, int QK, void Deq(device const Block*, short, thread half4x4&)>
kernel void poly_dq_m3(constant MmArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint per = uint(a.ni) / 16u;
    const uint r = i / per;
    const uint k = (i % per) * 16u;
    if (r >= uint(a.no)) return;
    half4x4 v;
    Deq(reinterpret_cast<device const Block*>(static_cast<device const uchar*>(a.p[0]) + ulong(r) * a.row_bytes) + k / QK,
        short((k % QK) / 16), v);
    device half4* dst = reinterpret_cast<device half4*>(static_cast<device half*>(a.p[1]) + ulong(r) * ulong(a.ni) + k);
    dst[0] = v[0];
    dst[1] = v[1];
    dst[2] = v[2];
    dst[3] = v[3];
}

// ---- 2. Dense GEMM: Y[m, n] = A[m, k] * B[n, k]^T with FP32 accumulation (poly_gemm_m3_*) ------------------------

static inline half m3_bf16_to_half_safe(ushort u) {
    const float f = as_type<float>(uint(u) << 16u);
    return half(clamp(f, -65504.0f, 65504.0f));
}
static inline half4 m3_bf16x4_to_half4_safe(ushort4 u) {
    const float4 f = as_type<float4>(uint4(u) << 16u);
    return half4(clamp(f, float4(-65504.0f), float4(65504.0f)));
}

template<int TM, int TN, int SGM, int SGN, bool B_IS_BF16 = false>
static inline void poly_gemm_m3_f16_body(device const half* A,
                                         device const void* B_raw,
                                         device float* Y,
                                         int dim_m, int dim_n, int dim_k,
                                         int ld_y, bool aligned16,
                                         threadgroup float4* smem,
                                         uint3 tg, ushort tid, ushort sg, ushort lane) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 32;
    constexpr int STRIDE = TK + 8;   // 40 halfs = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 16 || SG_N == 32, "SG_N must be 16 or 32");

    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= dim_m || f0 >= dim_n) return;

    threadgroup half* sa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* sb = sa + TM * STRIDE;

    device const half* B = static_cast<device const half*>(B_raw);
    device const ushort* B_u16 = static_cast<device const ushort*>(B_raw);

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (aligned16 && r0 + TM <= dim_m && f0 + TN <= dim_n && (dim_k % TK) == 0) {
        // Aligned interior fast path: 128-bit (uint4 = 8 halfs) coalesced loads, zero bounds checks or multiplies in K-loop.
        constexpr int kU4PerRow = TK / 8;            // 4 uint4s per row
        constexpr int kStrideU4 = STRIDE / 8;       // 5 uint4s per padded TGSM row
        constexpr int kRowsPerStep = NTH / kU4PerRow;
        const ulong row_u4 = ulong(dim_k >> 3);
        const int m_tid = int(tid) / kU4PerRow;
        const int u4_col = int(tid) % kU4PerRow;
        device const uint4* a_ptr = reinterpret_cast<device const uint4*>(A + ulong(r0 + m_tid) * ulong(dim_k)) + u4_col;
        device const uint4* b_ptr = reinterpret_cast<device const uint4*>(B + ulong(f0 + m_tid) * ulong(dim_k)) + u4_col;
        threadgroup uint4* sa_u4 = reinterpret_cast<threadgroup uint4*>(sa) + m_tid * kStrideU4 + u4_col;
        threadgroup uint4* sb_u4 = reinterpret_cast<threadgroup uint4*>(sb) + m_tid * kStrideU4 + u4_col;

        for (int k0 = 0; k0 < dim_k; k0 += TK) {
            #pragma unroll
            for (int r_off = 0; r_off < TM; r_off += kRowsPerStep) {
                if (r_off + m_tid < TM) {
                    sa_u4[r_off * kStrideU4] = a_ptr[ulong(r_off) * row_u4];
                }
            }
            #pragma unroll
            for (int n_off = 0; n_off < TN; n_off += kRowsPerStep) {
                if (n_off + m_tid < TN) {
                    const uint4 u = b_ptr[ulong(n_off) * row_u4];
                    if (B_IS_BF16) {
                        const ushort4 lo = as_type<ushort4>(u.xy);
                        const ushort4 hi = as_type<ushort4>(u.zw);
                        const half4 hlo = m3_bf16x4_to_half4_safe(lo);
                        const half4 hhi = m3_bf16x4_to_half4_safe(hi);
                        sb_u4[n_off * kStrideU4] = uint4(as_type<uint2>(hlo), as_type<uint2>(hhi));
                    } else {
                        sb_u4[n_off * kStrideU4] = u;
                    }
                }
            }
            a_ptr += kU4PerRow;
            b_ptr += kU4PerRow;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[RM];
                simdgroup_half8x8 mb[RN];
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    #pragma unroll
                    for (int in = 0; in < RN; ++in) {
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(ld_y);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(ld_y), ulong2(0, 0), false);
            }
        }
        return;
    }

    for (int k0 = 0; k0 < dim_k; k0 += TK) {
        if (k0 + TK <= dim_k) {
            #pragma unroll
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                half4 v = half4(0.0h);
                if (r < dim_m) {
                    v = half4(*reinterpret_cast<device const packed_half4*>(A + ulong(r) * ulong(dim_k) + ulong(k0 + kk)));
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            #pragma unroll
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                half4 v = half4(0.0h);
                if (f < dim_n) {
                    const ulong base = ulong(f) * ulong(dim_k) + ulong(k0 + kk);
                    if (B_IS_BF16) {
                        v = m3_bf16x4_to_half4_safe(ushort4(*reinterpret_cast<device const packed_ushort4*>(B_u16 + base)));
                    } else {
                        v = half4(*reinterpret_cast<device const packed_half4*>(B + base));
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        } else {
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (r < dim_m) {
                    const ulong base = ulong(r) * ulong(dim_k) + ulong(k);
                    if (k + 4 <= dim_k) {
                        v = half4(*reinterpret_cast<device const packed_half4*>(A + base));
                    } else if (k < dim_k) {
                        v[0] = A[base + 0u];
                        if (k + 1 < dim_k) v[1] = A[base + 1u];
                        if (k + 2 < dim_k) v[2] = A[base + 2u];
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (f < dim_n) {
                    const ulong base = ulong(f) * ulong(dim_k) + ulong(k);
                    if (k + 4 <= dim_k) {
                        if (B_IS_BF16) {
                            v = m3_bf16x4_to_half4_safe(ushort4(*reinterpret_cast<device const packed_ushort4*>(B_u16 + base)));
                        } else {
                            v = half4(*reinterpret_cast<device const packed_half4*>(B + base));
                        }
                    } else if (k < dim_k) {
                        if (B_IS_BF16) {
                            v[0] = m3_bf16_to_half_safe(B_u16[base + 0u]);
                            if (k + 1 < dim_k) v[1] = m3_bf16_to_half_safe(B_u16[base + 1u]);
                            if (k + 2 < dim_k) v[2] = m3_bf16_to_half_safe(B_u16[base + 2u]);
                        } else {
                            v[0] = B[base + 0u];
                            if (k + 1 < dim_k) v[1] = B[base + 1u];
                            if (k + 2 < dim_k) v[2] = B[base + 2u];
                        }
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + TM <= dim_m && f0 + TN <= dim_n) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(ld_y);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(ld_y), ulong2(0, 0), false);
            }
        }
        return;
    }

    // Edge tile: stage one 8 x SG_N band per simdgroup through reused TGSM (safe for arbitrary m, n, ld_y)
    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (SG_N == 32) {
            const int f = f_sg + int(lane);
            if (f < dim_n) {
                #pragma unroll
                for (int dr = 0; dr < 8; ++dr) {
                    const int r = r_sg + im * 8 + dr;
                    if (r < dim_m) {
                        Y[ulong(r) * ulong(ld_y) + ulong(f)] = sy[dr * 32 + int(lane)];
                    }
                }
            }
        } else {
            const int dr_sub = int(lane >> 4);
            const int dc = int(lane & 15u);
            const int f = f_sg + dc;
            if (f < dim_n) {
                #pragma unroll
                for (int dr = 0; dr < 8; dr += 2) {
                    const int r = r_sg + im * 8 + dr + dr_sub;
                    if (r < dim_m) {
                        Y[ulong(r) * ulong(ld_y) + ulong(f)] = sy[(dr + dr_sub) * 16 + dc];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<int TM, int TN, int SGM, int SGN, bool B_IS_BF16 = false>
kernel void poly_gemm_m3_f16(constant GemmArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int TK = 32;
    constexpr int STRIDE = TK + 8;
    constexpr int SG_N = TN / SGN;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    poly_gemm_m3_f16_body<TM, TN, SGM, SGN, B_IS_BF16>(
        static_cast<device const half*>(a.p[0]),
        a.p[1],
        static_cast<device float*>(a.p[2]),
        a.m, a.n, a.k, a.n, a.pad != 0,
        smem, tg, tid, sg, lane);
}

template<int TM, int TN, int SGM, int SGN>
kernel void poly_gemm_m3_slice_f16(constant GemmSliceArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int TK = 32;
    constexpr int STRIDE = TK + 8;
    constexpr int SG_N = TN / SGN;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    device const half* A = static_cast<device const half*>(a.p[0]) + ulong(a.m_off) * ulong(a.k);
    device const void* B = a.p[1];
    device float* Y = static_cast<device float*>(a.p[2]) + ulong(a.m_off) * ulong(a.ld_y) + ulong(a.n_off);
    const bool aligned16 =
        (((reinterpret_cast<ulong>(A) | reinterpret_cast<ulong>(B)) & 15ul) == 0ul) && ((a.k & 7) == 0);
    poly_gemm_m3_f16_body<TM, TN, SGM, SGN, false>(
        A, B, Y, a.m, a.n, a.k, a.ld_y, aligned16,
        smem, tg, tid, sg, lane);
}

// Mode: 0 = float32, 1 = fp16 (half), 2 = bf16 (ushort bit-shifted to float32 — no MSL bfloat keyword for MSL 3.1 / Apple7).
template<int Mode>
static inline float m3_load1_f32(device const void* base, ulong idx) {
    if (Mode == 0) {
        return static_cast<device const float*>(base)[idx];
    } else if (Mode == 1) {
        return float(static_cast<device const half*>(base)[idx]);
    } else {
        const ushort u = static_cast<device const ushort*>(base)[idx];
        return as_type<float>(uint(u) << 16u);
    }
}

template<int Mode>
static inline float4 m3_load4_f32(device const void* base, ulong idx) {
    if (Mode == 0) {
        return float4(*reinterpret_cast<device const packed_float4*>(static_cast<device const float*>(base) + idx));
    } else if (Mode == 1) {
        return float4(half4(*reinterpret_cast<device const packed_half4*>(static_cast<device const half*>(base) + idx)));
    } else {
        const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(static_cast<device const ushort*>(base) + idx));
        return as_type<float4>(uint4(u) << 16u);
    }
}

template<int ModeA, int ModeB, int TM, int TN, int SGM, int SGN>
kernel void poly_gemm_m3_f32(constant GemmArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 16;
    constexpr int STRIDE = TK + 4;   // 20 floats = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(float));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 16 || SG_N == 32, "SG_N must be 16 or 32");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n) return;

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup float* sa = reinterpret_cast<threadgroup float*>(smem);
    threadgroup float* sb = sa + TM * STRIDE;

    device const void* A = a.p[0];
    device const void* B = a.p[1];
    device float* Y = static_cast<device float*>(a.p[2]);

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < a.k; k0 += TK) {
        if (k0 + TK <= a.k) {
            #pragma unroll
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                float4 v = float4(0.0f);
                if (r < a.m) {
                    v = m3_load4_f32<ModeA>(A, ulong(r) * ulong(a.k) + ulong(k0 + kk));
                }
                *reinterpret_cast<threadgroup float4*>(sa + m * STRIDE + kk) = v;
            }
            #pragma unroll
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                float4 v = float4(0.0f);
                if (f < a.n) {
                    v = m3_load4_f32<ModeB>(B, ulong(f) * ulong(a.k) + ulong(k0 + kk));
                }
                *reinterpret_cast<threadgroup float4*>(sb + n * STRIDE + kk) = v;
            }
        } else {
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                const int k = k0 + kk;
                float4 v = float4(0.0f);
                if (r < a.m) {
                    const ulong base = ulong(r) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = m3_load4_f32<ModeA>(A, base);
                    } else if (k < a.k) {
                        v[0] = m3_load1_f32<ModeA>(A, base + 0u);
                        if (k + 1 < a.k) v[1] = m3_load1_f32<ModeA>(A, base + 1u);
                        if (k + 2 < a.k) v[2] = m3_load1_f32<ModeA>(A, base + 2u);
                    }
                }
                *reinterpret_cast<threadgroup float4*>(sa + m * STRIDE + kk) = v;
            }
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                const int k = k0 + kk;
                float4 v = float4(0.0f);
                if (f < a.n) {
                    const ulong base = ulong(f) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = m3_load4_f32<ModeB>(B, base);
                    } else if (k < a.k) {
                        v[0] = m3_load1_f32<ModeB>(B, base + 0u);
                        if (k + 1 < a.k) v[1] = m3_load1_f32<ModeB>(B, base + 1u);
                        if (k + 2 < a.k) v[2] = m3_load1_f32<ModeB>(B, base + 2u);
                    }
                }
                *reinterpret_cast<threadgroup float4*>(sb + n * STRIDE + kk) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 ma[RM];
            simdgroup_float8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + TM <= a.m && f0 + TN <= a.n) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (SG_N == 32) {
            const int f = f_sg + int(lane);
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; ++dr) {
                    const int r = r_sg + im * 8 + dr;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[dr * 32 + int(lane)];
                    }
                }
            }
        } else {
            const int dr_sub = int(lane >> 4);
            const int dc = int(lane & 15u);
            const int f = f_sg + dc;
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; dr += 2) {
                    const int r = r_sg + im * 8 + dr + dr_sub;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[(dr + dr_sub) * 16 + dc];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define GEMM_M3_F16(TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_half_half_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f16<TM, TN, SGM, SGN>) poly_gemm_m3_f16<TM, TN, SGM, SGN>;

#define GEMM_M3_BF16_F16(TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_half_bfloat_f16_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f16<TM, TN, SGM, SGN, true>) poly_gemm_m3_f16<TM, TN, SGM, SGN, true>;

#define GEMM_M3_F32(TAG, MA, MB, TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_" TAG "_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f32<MA, MB, TM, TN, SGM, SGN>) poly_gemm_m3_f32<MA, MB, TM, TN, SGM, SGN>;

#define GEMM_M3_F32_TILES(TAG, MA, MB) \
    GEMM_M3_F32(TAG, MA, MB, 16, 32, 1, 1, 1) \
    GEMM_M3_F32(TAG, MA, MB, 16, 64, 1, 2, 2) \
    GEMM_M3_F32(TAG, MA, MB, 32, 64, 2, 2, 4) \
    GEMM_M3_F32(TAG, MA, MB, 64, 32, 2, 2, 4) \
    GEMM_M3_F32(TAG, MA, MB, 64, 64, 2, 2, 4)

GEMM_M3_F16(16, 32, 1, 1, 1)
GEMM_M3_F16(16, 64, 1, 2, 2)
GEMM_M3_F16(32, 64, 2, 2, 4)
GEMM_M3_F16(64, 32, 2, 2, 4)
GEMM_M3_F16(64, 64, 2, 2, 4)

template [[host_name("poly_gemm_m3_slice_half_half_64_64_4")]]
kernel decltype(poly_gemm_m3_slice_f16<64, 64, 2, 2>) poly_gemm_m3_slice_f16<64, 64, 2, 2>;

GEMM_M3_BF16_F16(16, 32, 1, 1, 1)
GEMM_M3_BF16_F16(16, 64, 1, 2, 2)
GEMM_M3_BF16_F16(32, 64, 2, 2, 4)
GEMM_M3_BF16_F16(64, 32, 2, 2, 4)
GEMM_M3_BF16_F16(64, 64, 2, 2, 4)

GEMM_M3_F32_TILES("half_bfloat", 1, 2)
GEMM_M3_F32_TILES("bfloat_bfloat", 2, 2)
GEMM_M3_F32_TILES("float", 0, 0)

// ---- 2b. Metal 3 Split-K Dense GEMM (poly_gemm_m3_*_sk_* + poly_gemm_m3_sk_reduce) -------------------------------
// Reuses GemmArgs: ks = a.pad & 0xFFFF, aligned16 = ((a.pad >> 16) != 0). Host guarantees k % (ks * 32) == 0.

template<int TM, int TN, int SGM, int SGN, bool B_IS_BF16 = false>
kernel void poly_gemm_m3_f16_sk(constant GemmArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 32;
    constexpr int STRIDE = TK + 8;   // 40 halfs = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 16 || SG_N == 32, "SG_N must be 16 or 32");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    const int ks = a.pad & 0xFFFF;
    const bool aligned16 = ((a.pad >> 16) != 0);
    const int s = int(tg.z);
    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n || ks <= 0 || s >= ks) return;

    const int k_chunk = a.k / ks;
    const int k_start = s * k_chunk;
    const int k_end = (s + 1 == ks) ? a.k : (k_start + k_chunk);

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup half* sa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* sb = sa + TM * STRIDE;

    device const half* A = static_cast<device const half*>(a.p[0]);
    device const half* B = static_cast<device const half*>(a.p[1]);
    device const ushort* B_u16 = static_cast<device const ushort*>(a.p[1]);
    device float* Y = static_cast<device float*>(a.p[2]) + ulong(s) * ulong(a.m) * ulong(a.n);

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (aligned16 && r0 + TM <= a.m && f0 + TN <= a.n && (k_start % TK) == 0 && (k_end % TK) == 0) {
        constexpr int kU4PerRow = TK / 8;            // 4 uint4s per row
        constexpr int kStrideU4 = STRIDE / 8;        // 5 uint4s per padded TGSM row
        constexpr int kRowsPerStep = NTH / kU4PerRow;
        const ulong row_u4 = ulong(a.k >> 3);
        const int m_tid = int(tid) / kU4PerRow;
        const int u4_col = int(tid) % kU4PerRow;
        device const uint4* a_ptr = reinterpret_cast<device const uint4*>(
            A + ulong(r0 + m_tid) * ulong(a.k) + ulong(k_start)) + u4_col;
        device const uint4* b_ptr = reinterpret_cast<device const uint4*>(
            B + ulong(f0 + m_tid) * ulong(a.k) + ulong(k_start)) + u4_col;
        threadgroup uint4* sa_u4 = reinterpret_cast<threadgroup uint4*>(sa) + m_tid * kStrideU4 + u4_col;
        threadgroup uint4* sb_u4 = reinterpret_cast<threadgroup uint4*>(sb) + m_tid * kStrideU4 + u4_col;

        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            #pragma unroll
            for (int r_off = 0; r_off < TM; r_off += kRowsPerStep) {
                if (r_off + m_tid < TM) {
                    sa_u4[r_off * kStrideU4] = a_ptr[ulong(r_off) * row_u4];
                }
            }
            #pragma unroll
            for (int n_off = 0; n_off < TN; n_off += kRowsPerStep) {
                if (n_off + m_tid < TN) {
                    const uint4 u = b_ptr[ulong(n_off) * row_u4];
                    if (B_IS_BF16) {
                        const ushort4 lo = as_type<ushort4>(u.xy);
                        const ushort4 hi = as_type<ushort4>(u.zw);
                        const half4 hlo = m3_bf16x4_to_half4_safe(lo);
                        const half4 hhi = m3_bf16x4_to_half4_safe(hi);
                        sb_u4[n_off * kStrideU4] = uint4(as_type<uint2>(hlo), as_type<uint2>(hhi));
                    } else {
                        sb_u4[n_off * kStrideU4] = u;
                    }
                }
            }
            a_ptr += kU4PerRow;
            b_ptr += kU4PerRow;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[RM];
                simdgroup_half8x8 mb[RN];
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    #pragma unroll
                    for (int in = 0; in < RN; ++in) {
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    for (int k0 = k_start; k0 < k_end; k0 += TK) {
        if (k0 + TK <= k_end) {
            #pragma unroll
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                half4 v = half4(0.0h);
                if (r < a.m) {
                    v = half4(*reinterpret_cast<device const packed_half4*>(A + ulong(r) * ulong(a.k) + ulong(k0 + kk)));
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            #pragma unroll
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                half4 v = half4(0.0h);
                if (f < a.n) {
                    const ulong base = ulong(f) * ulong(a.k) + ulong(k0 + kk);
                    if (B_IS_BF16) {
                        v = m3_bf16x4_to_half4_safe(ushort4(*reinterpret_cast<device const packed_ushort4*>(B_u16 + base)));
                    } else {
                        v = half4(*reinterpret_cast<device const packed_half4*>(B + base));
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        } else {
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (r < a.m) {
                    const ulong base = ulong(r) * ulong(a.k) + ulong(k);
                    if (k + 4 <= k_end) {
                        v = half4(*reinterpret_cast<device const packed_half4*>(A + base));
                    } else if (k < k_end) {
                        v[0] = A[base + 0u];
                        if (k + 1 < k_end) v[1] = A[base + 1u];
                        if (k + 2 < k_end) v[2] = A[base + 2u];
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (f < a.n) {
                    const ulong base = ulong(f) * ulong(a.k) + ulong(k);
                    if (k + 4 <= k_end) {
                        if (B_IS_BF16) {
                            v = m3_bf16x4_to_half4_safe(ushort4(*reinterpret_cast<device const packed_ushort4*>(B_u16 + base)));
                        } else {
                            v = half4(*reinterpret_cast<device const packed_half4*>(B + base));
                        }
                    } else if (k < k_end) {
                        if (B_IS_BF16) {
                            v[0] = m3_bf16_to_half_safe(B_u16[base + 0u]);
                            if (k + 1 < k_end) v[1] = m3_bf16_to_half_safe(B_u16[base + 1u]);
                            if (k + 2 < k_end) v[2] = m3_bf16_to_half_safe(B_u16[base + 2u]);
                        } else {
                            v[0] = B[base + 0u];
                            if (k + 1 < k_end) v[1] = B[base + 1u];
                            if (k + 2 < k_end) v[2] = B[base + 2u];
                        }
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + TM <= a.m && f0 + TN <= a.n) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (SG_N == 32) {
            const int f = f_sg + int(lane);
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; ++dr) {
                    const int r = r_sg + im * 8 + dr;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[dr * 32 + int(lane)];
                    }
                }
            }
        } else {
            const int dr_sub = int(lane >> 4);
            const int dc = int(lane & 15u);
            const int f = f_sg + dc;
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; dr += 2) {
                    const int r = r_sg + im * 8 + dr + dr_sub;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[(dr + dr_sub) * 16 + dc];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void poly_gemm_m3_sk_reduce(constant GemmArgs& a [[buffer(0)]],
                                   uint gid [[thread_position_in_grid]]) {
    const ulong tot = ulong(a.m) * ulong(a.n);
    const ulong idx = ulong(gid) * 4ul;
    if (idx >= tot) return;
    const int ks = a.pad;
    device const float* part = static_cast<device const float*>(a.p[0]);
    device float* y = static_cast<device float*>(a.p[1]);
    if (((reinterpret_cast<ulong>(part) & 15ul) == 0ul) && ((tot & 3ul) == 0ul) && idx + 4ul <= tot) {
        float4 sum = *reinterpret_cast<device const float4*>(part + idx);
        for (int s = 1; s < ks; ++s) {
            sum += *reinterpret_cast<device const float4*>(part + ulong(s) * tot + idx);
        }
        *reinterpret_cast<device packed_float4*>(y + idx) = packed_float4(sum);
    } else {
        const ulong end = min(idx + 4ul, tot);
        for (ulong i = idx; i < end; ++i) {
            float sum = part[i];
            for (int s = 1; s < ks; ++s) {
                sum += part[ulong(s) * tot + i];
            }
            y[i] = sum;
        }
    }
}

#define GEMM_M3_F16_SK(TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_half_half_sk_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f16_sk<TM, TN, SGM, SGN, false>) poly_gemm_m3_f16_sk<TM, TN, SGM, SGN, false>;

#define GEMM_M3_BF16_F16_SK(TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_half_bfloat_f16_sk_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f16_sk<TM, TN, SGM, SGN, true>) poly_gemm_m3_f16_sk<TM, TN, SGM, SGN, true>;

GEMM_M3_F16_SK(64, 32, 2, 2, 4)
GEMM_M3_F16_SK(32, 64, 2, 2, 4)
GEMM_M3_F16_SK(64, 64, 2, 2, 4)

GEMM_M3_BF16_F16_SK(64, 32, 2, 2, 4)
GEMM_M3_BF16_F16_SK(32, 64, 2, 2, 4)
GEMM_M3_BF16_F16_SK(64, 64, 2, 2, 4)

// ---- 3. Fused quantized dequant + simdgroup_half8x8 GEMM (poly_mm_m3_* & poly_mm_m3_idx_*) -----------------------

template<typename Block, int QK, void Deq(device const Block*, short, thread half4x4&),
         int TM, int TN, int TK, int SGM, int SGN, bool BY_IDX>
kernel void poly_mm_m3(constant MmArgs& a [[buffer(0)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int STRIDE = TK + 8;   // 40 halfs = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TK == 32, "poly_mm_m3 expects TK == 32");
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 32, "poly_mm_m3 tiles use SG_N == 32 for full-simdgroup coalesced stores");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    device const int* bounds = static_cast<device const int*>(a.p[4]);
    const int e = int(tg.z);
    const int lo = bounds ? bounds[e] : 0;
    const int hi = bounds ? bounds[e + 1] : a.total;
    const int r0 = lo + int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= hi || f0 >= a.no) return;

    device const int* ids = static_cast<device const int*>(a.p[3]);
    device const int* from = BY_IDX ? static_cast<device const int*>(a.p[5]) : nullptr;
    device const long* at = static_cast<device const long*>(a.p[6]);
    device const uchar* base_e = a.p[0]
        ? (static_cast<device const uchar*>(a.p[0]) + (at ? ulong(at[e]) : ulong(e) * a.stride))
        : static_cast<device const uchar* device const*>(a.p[6])[e];
    device const uchar* w0 = base_e + ulong(f0) * a.row_bytes;
    device const half* x_base = static_cast<device const half*>(a.p[1]);
    device float* y = static_cast<device float*>(a.p[2]);

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup half* xa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* wb = xa + TM * STRIDE;

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < a.ni; k0 += TK) {
        #pragma unroll
        for (int it = int(tid); it < TN * (TK / 16); it += NTH) {
            const int n = it / (TK / 16);
            const int kk = (it % (TK / 16)) * 16;
            const int k = k0 + kk;
            half4x4 v = half4x4(0.0h);
            if (f0 + n < a.no) {
                Deq(reinterpret_cast<device const Block*>(w0 + ulong(n) * a.row_bytes) + k / QK,
                    short((k % QK) / 16), v);
            }
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(wb + n * STRIDE + kk);
            dst[0] = v[0];
            dst[1] = v[1];
            dst[2] = v[2];
            dst[3] = v[3];
        }
        #pragma unroll
        for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
            const int m = it / (TK / 4);
            const int kk = (it % (TK / 4)) * 4;
            const int r = r0 + m;
            half4 xv = half4(0.0h);
            if (r < hi) {
                const int src = BY_IDX ? (from ? from[r] : r) : r;
                xv = *reinterpret_cast<device const half4*>(x_base + ulong(src) * ulong(a.ni) + ulong(k0 + kk));
            }
            *reinterpret_cast<threadgroup half4*>(xa + m * STRIDE + kk) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], xa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], wb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!ids && r0 + TM <= hi && f0 + TN <= a.no) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * a.ld;
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], y + row_off + ulong(f_sg + in * 8), a.ld, ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    const int f = f_sg + int(lane);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int dr = 0; dr < 8; ++dr) {
            const int r = r_sg + im * 8 + dr;
            if (r < hi) {
                const ulong dst_row = ulong(ids ? ids[r] : r);
                if (f < a.no) {
                    y[dst_row * a.ld + ulong(f)] = sy[dr * 32 + int(lane)];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MM3_(name, QK, TM, TN, TK, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] \
    kernel decltype(poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, false>) \
    poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, false>;

#define MM3_IDX_(name, QK, TM, TN, TK, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_idx_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] \
    kernel decltype(poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, true>) \
    poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, true>;

#define MM3_TYPE(name, QK) \
    template [[host_name("poly_dq_m3_" #name)]] \
    kernel decltype(poly_dq_m3<block_##name, QK, dequantize_##name<half4x4>>) \
    poly_dq_m3<block_##name, QK, dequantize_##name<half4x4>>; \
    MM3_(name, QK, 8,  64, 32, 1, 2, 2) \
    MM3_(name, QK, 16, 64, 32, 1, 2, 2) \
    MM3_(name, QK, 16, 32, 32, 2, 1, 2) \
    MM3_(name, QK, 32, 64, 32, 2, 2, 4) \
    MM3_(name, QK, 64, 64, 32, 2, 2, 4) \
    MM3_IDX_(name, QK, 8,  64, 32, 1, 2, 2) \
    MM3_IDX_(name, QK, 16, 64, 32, 1, 2, 2) \
    MM3_IDX_(name, QK, 32, 64, 32, 2, 2, 4) \
    MM3_IDX_(name, QK, 64, 64, 32, 2, 2, 4)

MM3_TYPE(q4_0, 32)
MM3_TYPE(q4_1, 32)
MM3_TYPE(q5_0, 32)
MM3_TYPE(q5_1, 32)
MM3_TYPE(q8_0, 32)
MM3_TYPE(q2_0, 64)
MM3_TYPE(mxfp4, 32)
MM3_TYPE(nvfp4, 64)
MM3_TYPE(q2_K, 256)
MM3_TYPE(q3_K, 256)
MM3_TYPE(q4_K, 256)
MM3_TYPE(q5_K, 256)
MM3_TYPE(q6_K, 256)
MM3_TYPE(iq2_xxs, 256)
MM3_TYPE(iq2_xs, 256)
MM3_TYPE(iq3_xxs, 256)
MM3_TYPE(iq1_s, 256)
MM3_TYPE(iq4_nl, 32)
MM3_TYPE(iq3_s, 256)
MM3_TYPE(iq2_s, 256)
MM3_TYPE(iq4_xs, 256)
MM3_TYPE(iq1_m, 256)

// ---- 4. Vectorized 32-element dequant helpers & TK=64 fused quantized GEMM (poly_mm_m3_v2) ----------------------

static inline uint4 m3_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
}

static inline uint4 m3_iq3_pair_to_h8(uint g0_u, uint g1_u, uint s, float dl) {
    const float4 dp = float4(dl);
    const float4 dn = float4(-dl);
    const uchar4 g0 = as_type<uchar4>(g0_u);
    const uchar4 g1 = as_type<uchar4>(g1_u);
    const bool4 m0 = (uint4(s) & uint4(1u, 2u, 4u, 8u)) != uint4(0u);
    const bool4 m1 = (uint4(s) & uint4(16u, 32u, 64u, 128u)) != uint4(0u);
    const half4 h0 = half4(float4(g0) * select(dp, dn, m0));
    const half4 h1 = half4(float4(g1) * select(dp, dn, m1));
    return m3_pack_h8(h0, h1);
}

inline void m3_deq32_q4_K(device const block_q4_K* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_q4_K) == 144 (16B multiple, alignof == 4 via half2); offsetof(qs) == 16 -> 4B-aligned packed_uint4 is safe.
    const int is = (sub32 >> 1) * 2;
    const int hi_nib = sub32 & 1;
    const uchar2 sc = get_scale_min_k4_just2(is, hi_nib, blk->scales);
    const float4 vdl = float4(float(blk->d) * float(sc[0]));
    const float4 vml = float4(-float(blk->dmin) * float(sc[1]));
    const uint sh = uint(hi_nib) * 4u;
    device const packed_uint4* qp = reinterpret_cast<device const packed_uint4*>(blk->qs + (sub32 >> 1) * 32);
    const uint4 w0 = (uint4(qp[0]) >> uint4(sh)) & uint4(0x0F0F0F0Fu);
    const uint4 w1 = (uint4(qp[1]) >> uint4(sh)) & uint4(0x0F0F0F0Fu);
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);
    out[0] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(w0.x)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(w0.y)), vdl, vml)));
    out[1] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(w0.z)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(w0.w)), vdl, vml)));
    out[2] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(w1.x)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(w1.y)), vdl, vml)));
    out[3] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(w1.z)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(w1.w)), vdl, vml)));
}

inline void m3_deq32_q5_K(device const block_q5_K* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_q5_K) == 176 (16B multiple, alignof == 4 via half2); offsetof(qh) == 16, offsetof(qs) == 48 -> 4B-aligned packed_uint4 is safe.
    const int is = (sub32 >> 1) * 2;
    const int hi_nib = sub32 & 1;
    const uchar2 sc = get_scale_min_k4_just2(is, hi_nib, blk->scales);
    const float4 vdl = float4(float(blk->d) * float(sc[0]));
    const float4 vml = float4(-float(blk->dmin) * float(sc[1]));
    const uint sh_l = uint(hi_nib) * 4u;
    const uint sh_h = uint(sub32);
    device const packed_uint4* qp = reinterpret_cast<device const packed_uint4*>(blk->qs + (sub32 >> 1) * 32);
    device const packed_uint4* hp = reinterpret_cast<device const packed_uint4*>(blk->qh);
    const uint4 q0 = ((uint4(qp[0]) >> uint4(sh_l)) & uint4(0x0F0F0F0Fu)) |
                     (((uint4(hp[0]) >> uint4(sh_h)) & uint4(0x01010101u)) << uint4(4u));
    const uint4 q1 = ((uint4(qp[1]) >> uint4(sh_l)) & uint4(0x0F0F0F0Fu)) |
                     (((uint4(hp[1]) >> uint4(sh_h)) & uint4(0x01010101u)) << uint4(4u));
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);
    out[0] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(q0.x)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(q0.y)), vdl, vml)));
    out[1] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(q0.z)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(q0.w)), vdl, vml)));
    out[2] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(q1.x)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(q1.y)), vdl, vml)));
    out[3] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(q1.z)), vdl, vml)),
                        half4(fma(float4(as_type<uchar4>(q1.w)), vdl, vml)));
}

inline void m3_deq32_q6_K(device const block_q6_K* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_q6_K) == 210 (2B aligned ONLY!): use 2B-aligned packed_ushort4 loads, NEVER 4B uint*.
    const float d_all = float(blk->d);
    const float dl0 = d_all * float(blk->scales[2 * sub32 + 0]);
    const float dl1 = d_all * float(blk->scales[2 * sub32 + 1]);
    const float4 vdl0 = float4(dl0), vml0 = float4(-dl0 * 32.0f);
    const float4 vdl1 = float4(dl1), vml1 = float4(-dl1 * 32.0f);

    device const packed_ushort4* qlp = reinterpret_cast<device const packed_ushort4*>(
        blk->ql + 64 * (sub32 >> 2) + 32 * (sub32 & 1));
    device const packed_ushort4* qhp = reinterpret_cast<device const packed_ushort4*>(
        blk->qh + 32 * (sub32 >> 2));

    const uint shr_h = uint(sub32 & 3) * 2u;
    const uint shr_l = uint((sub32 & 2) << 1);
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort4 lu = ushort4(qlp[i]);
        const ushort4 hu = ushort4(qhp[i]);
        const uint w_l0 = as_type<uint>(lu.xy);
        const uint w_l1 = as_type<uint>(lu.zw);
        const uint w_h0 = as_type<uint>(hu.xy);
        const uint w_h1 = as_type<uint>(hu.zw);
        const uint q0 = ((w_l0 >> shr_l) & 0x0F0F0F0Fu) | (((w_h0 >> shr_h) & 0x03030303u) << 4u);
        const uint q1 = ((w_l1 >> shr_l) & 0x0F0F0F0Fu) | (((w_h1 >> shr_h) & 0x03030303u) << 4u);
        const float4 vdl = (i < 2) ? vdl0 : vdl1;
        const float4 vml = (i < 2) ? vml0 : vml1;
        out[i] = m3_pack_h8(half4(fma(float4(as_type<uchar4>(q0)), vdl, vml)),
                            half4(fma(float4(as_type<uchar4>(q1)), vdl, vml)));
    }
}

inline void m3_deq32_q8_0(device const block_q8_0* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_q8_0) == 34 (2B aligned ONLY!), offsetof(qs) == 2 -> 2B-aligned packed_ushort4 is safe.
    (void)sub32;
    const half4 vd = half4(blk->d);
    device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(blk->qs);
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort4 u = ushort4(qp[i]);
        const half4 h0 = half4(as_type<char4>(u.xy)) * vd;
        const half4 h1 = half4(as_type<char4>(u.zw)) * vd;
        out[i] = m3_pack_h8(h0, h1);
    }
}

inline void m3_deq32_iq3_xxs(device const block_iq3_xxs* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_iq3_xxs) == 98 (2B aligned ONLY!), offsetof(qs) == 2 -> 2B-aligned packed_ushort{2,4} is safe.
    device const packed_ushort2* gasp = reinterpret_cast<device const packed_ushort2*>(blk->qs + 64 + 4 * sub32);
    const uint aux32 = as_type<uint>(ushort2(*gasp));
    const float dl = float(blk->d) * (0.5f + float(aux32 >> 28u)) * 0.5f;
    const ushort4 q3u = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + 8 * sub32));
    const uchar4 q3_lo = as_type<uchar4>(q3u.xy);
    const uchar4 q3_hi = as_type<uchar4>(q3u.zw);
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);
    out[0] = m3_iq3_pair_to_h8(iq3xxs_grid[q3_lo.x], iq3xxs_grid[q3_lo.y], ksigns_iq2xs[(aux32 >>  0u) & 127u], dl);
    out[1] = m3_iq3_pair_to_h8(iq3xxs_grid[q3_lo.z], iq3xxs_grid[q3_lo.w], ksigns_iq2xs[(aux32 >>  7u) & 127u], dl);
    out[2] = m3_iq3_pair_to_h8(iq3xxs_grid[q3_hi.x], iq3xxs_grid[q3_hi.y], ksigns_iq2xs[(aux32 >> 14u) & 127u], dl);
    out[3] = m3_iq3_pair_to_h8(iq3xxs_grid[q3_hi.z], iq3xxs_grid[q3_hi.w], ksigns_iq2xs[(aux32 >> 21u) & 127u], dl);
}

inline void m3_deq32_iq3_s(device const block_iq3_s* blk, short sub32, threadgroup half* dst) {
    // sizeof(block_iq3_s) == 110 (2B aligned ONLY!), offsetof(qs) == 2, offsetof(signs) == 74 -> 2B-aligned packed_ushort{2,4} is safe.
    const uint sc4 = (uint(blk->scales[sub32 >> 1]) >> uint((sub32 & 1) * 4)) & 0xFu;
    const float dl = float(blk->d) * float(1u + 2u * sc4);
    const uint qh = uint(blk->qh[sub32]);
    const uchar4 sg = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->signs + 4 * sub32)));
    const ushort4 qsu = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + 8 * sub32));
    const uchar4 qs_lo = as_type<uchar4>(qsu.xy);
    const uchar4 qs_hi = as_type<uchar4>(qsu.zw);
    threadgroup uint4* out = reinterpret_cast<threadgroup uint4*>(dst);
    out[0] = m3_iq3_pair_to_h8(iq3s_grid[uint(qs_lo.x) | ((qh << 8u) & 256u)],
                               iq3s_grid[uint(qs_lo.y) | ((qh << 7u) & 256u)], sg.x, dl);
    out[1] = m3_iq3_pair_to_h8(iq3s_grid[uint(qs_lo.z) | ((qh << 6u) & 256u)],
                               iq3s_grid[uint(qs_lo.w) | ((qh << 5u) & 256u)], sg.y, dl);
    out[2] = m3_iq3_pair_to_h8(iq3s_grid[uint(qs_hi.x) | ((qh << 4u) & 256u)],
                               iq3s_grid[uint(qs_hi.y) | ((qh << 3u) & 256u)], sg.z, dl);
    out[3] = m3_iq3_pair_to_h8(iq3s_grid[uint(qs_hi.z) | ((qh << 2u) & 256u)],
                               iq3s_grid[uint(qs_hi.w) | ((qh << 1u) & 256u)], sg.w, dl);
}

template<typename Block, int QK, void Deq32(device const Block*, short, threadgroup half*),
         int TM, int TN, int SGM, int SGN, bool BY_IDX>
kernel void poly_mm_m3_v2(constant MmArgs& a [[buffer(0)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 64;
    constexpr int STRIDE = TK + 8;   // 72 halfs = 144 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    constexpr int kU4PerRow = TK / 8;         // 8 uint4s per row
    constexpr int kStrideU4 = STRIDE / 8;     // 9 uint4s per padded TGSM row
    constexpr int kRowsPerStep = NTH / kU4PerRow;
    static_assert(TM == 8 || TM == 16 || TM == 32, "poly_mm_m3_v2 supports TM in {8, 16, 32} (TK=64 TGSM <= 16 KiB)");
    static_assert(TN == 64, "poly_mm_m3_v2 expects TN == 64");
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 32, "poly_mm_m3_v2 tiles use SG_N == 32 for full-simdgroup coalesced stores");
    static_assert(NTH % kU4PerRow == 0 && TM % kRowsPerStep == 0, "xa uint4 tile loader must divide evenly");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    device const int* bounds = static_cast<device const int*>(a.p[4]);
    const int e = int(tg.z);
    const int lo = bounds ? bounds[e] : 0;
    const int hi = bounds ? bounds[e + 1] : a.total;
    const int r0 = lo + int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= hi || f0 >= a.no) return;

    device const int* ids = static_cast<device const int*>(a.p[3]);
    device const int* from = BY_IDX ? static_cast<device const int*>(a.p[5]) : nullptr;
    device const long* at = static_cast<device const long*>(a.p[6]);
    device const uchar* base_e = a.p[0]
        ? (static_cast<device const uchar*>(a.p[0]) + (at ? ulong(at[e]) : ulong(e) * a.stride))
        : static_cast<device const uchar* device const*>(a.p[6])[e];
    device const uchar* w0 = base_e + ulong(f0) * a.row_bytes;
    device const half* x_base = static_cast<device const half*>(a.p[1]);
    device float* y = static_cast<device float*>(a.p[2]);

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup half* xa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* wb = xa + TM * STRIDE;

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    const bool x_a16 = ((reinterpret_cast<ulong>(x_base) & 15ul) == 0ul) && ((a.ni & 7) == 0);
    const bool xa_fast = (!BY_IDX) && (r0 + TM <= hi) && x_a16;
    const ulong row_u4 = ulong(a.ni >> 3);
    const int m_tid = int(tid) / kU4PerRow;
    const int u4_col = int(tid) % kU4PerRow;
    device const uint4* x_ptr = xa_fast
        ? (reinterpret_cast<device const uint4*>(x_base + ulong(r0 + m_tid) * ulong(a.ni)) + u4_col)
        : nullptr;
    threadgroup uint4* xa_u4 = reinterpret_cast<threadgroup uint4*>(xa) + m_tid * kStrideU4 + u4_col;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < a.ni; k0 += TK) {
        #pragma unroll
        for (int it = int(tid); it < TN * (TK / 32); it += NTH) {
            const int n = it >> 1;
            const int kk = (it & 1) * 32;
            threadgroup half* dst = wb + n * STRIDE + kk;
            if (f0 + n < a.no) {
                const int k = k0 + kk;
                Deq32(reinterpret_cast<device const Block*>(w0 + ulong(n) * a.row_bytes) + k / QK,
                      short((k % QK) / 32), dst);
            } else {
                threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst);
                z[0] = uint4(0u);
                z[1] = uint4(0u);
                z[2] = uint4(0u);
                z[3] = uint4(0u);
            }
        }
        if (xa_fast) {
            #pragma unroll
            for (int r_off = 0; r_off < TM; r_off += kRowsPerStep) {
                xa_u4[r_off * kStrideU4] = x_ptr[ulong(r_off) * row_u4];
            }
            x_ptr += kU4PerRow;
        } else {
            #pragma unroll
            for (int r_off = 0; r_off < TM; r_off += kRowsPerStep) {
                const int m = r_off + m_tid;
                const int r = r0 + m;
                uint4 xv = uint4(0u);
                if (r < hi) {
                    const int src = BY_IDX ? (from ? from[r] : r) : r;
                    device const half* xp = x_base + ulong(src) * ulong(a.ni) + ulong(k0 + u4_col * 8);
                    if (x_a16) {
                        xv = *reinterpret_cast<device const uint4*>(xp);
                    } else {
                        const half4 h0 = half4(*reinterpret_cast<device const packed_half4*>(xp));
                        const half4 h1 = half4(*reinterpret_cast<device const packed_half4*>(xp + 4));
                        xv = m3_pack_h8(h0, h1);
                    }
                }
                xa_u4[r_off * kStrideU4] = xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], xa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], wb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!ids && r0 + TM <= hi && f0 + TN <= a.no) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * a.ld;
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], y + row_off + ulong(f_sg + in * 8), a.ld, ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    const int f = f_sg + int(lane);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int dr = 0; dr < 8; ++dr) {
            const int r = r_sg + im * 8 + dr;
            if (r < hi) {
                const ulong dst_row = ulong(ids ? ids[r] : r);
                if (f < a.no) {
                    y[dst_row * a.ld + ulong(f)] = sy[dr * 32 + int(lane)];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MM3_V2_(name, QK, TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_" #name "_" #TM "_" #TN "_64_" #SG)]] \
    kernel decltype(poly_mm_m3_v2<block_##name, QK, m3_deq32_##name, TM, TN, SGM, SGN, false>) \
    poly_mm_m3_v2<block_##name, QK, m3_deq32_##name, TM, TN, SGM, SGN, false>;

#define MM3_V2_IDX_(name, QK, TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_idx_" #name "_" #TM "_" #TN "_64_" #SG)]] \
    kernel decltype(poly_mm_m3_v2<block_##name, QK, m3_deq32_##name, TM, TN, SGM, SGN, true>) \
    poly_mm_m3_v2<block_##name, QK, m3_deq32_##name, TM, TN, SGM, SGN, true>;

#define MM3_V2_TYPE(name, QK) \
    MM3_V2_(name, QK,  8, 64, 1, 2, 2) \
    MM3_V2_(name, QK, 16, 64, 1, 2, 2) \
    MM3_V2_(name, QK, 32, 64, 2, 2, 4) \
    MM3_V2_IDX_(name, QK,  8, 64, 1, 2, 2) \
    MM3_V2_IDX_(name, QK, 16, 64, 1, 2, 2) \
    MM3_V2_IDX_(name, QK, 32, 64, 2, 2, 4)

MM3_V2_TYPE(q4_K, 256)
MM3_V2_TYPE(q5_K, 256)
MM3_V2_TYPE(q6_K, 256)
MM3_V2_TYPE(q8_0, 32)
MM3_V2_TYPE(iq3_xxs, 256)
MM3_V2_TYPE(iq3_s, 256)
