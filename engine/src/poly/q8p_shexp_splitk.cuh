// src/poly/q8p_shexp_splitk.cuh - W2-2b opt-in Split-K=4 fused shared-expert Gate+Up q8_planes INT8 TC GEMM +
// SwiGLU + Q8_1 quantization (STRATA_POLY_CUDA_LOW_CTA_OCC=1, default OFF).
//
// Included inside `namespace strata::poly::prefill_q8 { namespace { ... } }` in prefill_q8_gemm.cu (CUDA only).
// Improves SM occupancy on narrow shared-expert shapes (4 <= ncols <= 32, n_out <= 1024, n_in >= 1024,
// (n_in & 511) == 0, (n_out & 31) == 0) by splitting K across 4 CTAs/tile (`grid=(col_tiles, n_out>>5, 4)`),
// then reducing the 4 exact FP32 partials and running the verbatim SwiGLU + clamp + Q8_1 epilogue.
//
// Per-(device, stream) scratch is 4 * 2 * 32 * 1024 * sizeof(float) = 1 MiB, allocated only when
// STRATA_POLY_CUDA_LOW_CTA_OCC=1 (0 B extra VRAM when OFF) and never allocated inside CUDA Graph capture.
#pragma once

constexpr int kShexpSplitK = 4;
constexpr int kShexpSplitkMaxCols = 32;
constexpr int kShexpSplitkMaxOut = 1024;
constexpr size_t kShexpSplitkBytes =
    static_cast<size_t>(kShexpSplitK) * 2u * static_cast<size_t>(kShexpSplitkMaxCols) *
    static_cast<size_t>(kShexpSplitkMaxOut) * sizeof(float);

struct ShexpSplitkSlot {
    cudaStream_t stream = nullptr;
    float* part = nullptr;
};

struct ShexpSplitkDevTable {
    std::vector<ShexpSplitkSlot> slots;
};

std::mutex g_shexp_splitk_mu;
ShexpSplitkDevTable g_shexp_splitk_devs[64];
std::atomic<int8_t> g_q8p_fsk4_8_ready[64];
std::atomic<int8_t> g_q8p_fsk4_16_ready[64];

inline float* try_get_shexp_splitk_scratch(int dev, cudaStream_t s) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(g_shexp_splitk_mu);
    for (const ShexpSplitkSlot& sl : g_shexp_splitk_devs[dev].slots) {
        if (sl.stream == s) return sl.part;
    }
    return nullptr;
}

inline float* ensure_shexp_splitk_scratch(int dev, cudaStream_t s) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    if (float* existing = try_get_shexp_splitk_scratch(dev, s)) return existing;

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        if (!pending) (void) cudaGetLastError();
        return nullptr;  // Fail-closed: never cudaMalloc inside CUDA Graph capture.
    }

    std::lock_guard<std::mutex> lk(g_shexp_splitk_mu);
    auto& slots = g_shexp_splitk_devs[dev].slots;
    for (const ShexpSplitkSlot& sl : slots) {
        if (sl.stream == s) return sl.part;
    }
    if (slots.size() >= 64u) return nullptr;

    float* buf = nullptr;
    if (cudaMalloc(&buf, kShexpSplitkBytes) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return nullptr;
    }
    try {
        slots.push_back(ShexpSplitkSlot{s, buf});
    } catch (...) {
        (void) cudaFree(buf);
        if (!pending) (void) cudaGetLastError();
        return nullptr;
    }
    return buf;
}

// Split-K=4 producer: 128 threads (4 warps: 2 warps gate, 2 warps up) per (col_tile, row_blk32, sk).
// No __restrict__ on dynamic activation/output pointers (`x`, `part`) for PDL ordering safety.
template <int CT>
__global__ void __launch_bounds__(128)
q8p_swiglu_fsk4_prod_kernel(const int8_t* __restrict__ gate_codes, const __half* __restrict__ gate_scales,
                            const int8_t* __restrict__ up_codes, const __half* __restrict__ up_scales,
                            const Q81Block* x, float* part,
                            int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kSwiStages<CT, 1>;
    constexpr int COLS = 8 * CT;
    constexpr int SB = kSwiStageBytes<CT, 1>;
    constexpr int NT = 128;
    constexpr int WPC = 512 / NT;
    static_assert(kSwiSmemBytes<CT, 1> >= 2 * COLS * 32 * static_cast<int>(sizeof(float)),
                  "partial store SMEM must fit in sw_smem");

    extern __shared__ __align__(128) uint8_t sw_smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mat_id = wp >> 1;  // 0 = gate, 1 = up
    const int rt = wp & 1;       // 0 = rows 0..15, 1 = rows 16..31
    const int nb = n_in >> 5;
    const int total_steps = nb >> 2;
    const int steps = total_steps >> 2;  // split-K = 4; caller guarantees (n_in & 511) == 0 so total_steps % 4 == 0
    const int sk = static_cast<int>(blockIdx.z);
    const int st0 = sk * steps;

    const int c0 = static_cast<int>(blockIdx.x) * COLS;
    const int nc = min(COLS, ncols - c0);
    if (nc <= 0) return;
    const int row0 = static_cast<int>(blockIdx.y) * 32;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(c0) * nb);

    __shared__ const int8_t* s_wrow[64];
    __shared__ const __half* s_srow[64];
    if (tid < 64) {
        const int is_up = tid >> 5;
        const int r = min(row0 + (tid & 31), n_out - 1);
        s_wrow[tid] = (is_up ? up_codes : gate_codes) + static_cast<size_t>(r) * n_in;
        s_srow[tid] = (is_up ? up_scales : gate_scales) + static_cast<size_t>(r) * nb;
    }
    __syncthreads();

    constexpr int AP = (9 * COLS + NT - 1) / NT;
    int aoff[AP], adst[AP];
#pragma unroll
    for (int j = 0; j < AP; ++j) {
        const int i = tid + j * NT;
        const int c = i / 9;
        const int part_idx = i - 9 * c;
        aoff[j] = (c < nc) ? (c * nb * 36 + part_idx * 16) : -1;
        adst[j] = c * kQcStride + part_idx * 16;
    }

    const auto request = [&](int st_local, int slot, bool acts) {
        const int st_abs = st0 + st_local;
        uint8_t* sm = sw_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int j = 0; j < AP; ++j) {
                if (aoff[j] >= 0) qc_cp16(sm + adst[j], xb + aoff[j] + 144 * st_abs);
            }
        } else {
#pragma unroll
            for (int j = 0; j < WPC; ++j) {
                const int i = tid + j * NT;  // 0..511 = 64 rows * 8 chunks of 16B
                qc_cp16(sm + COLS * kQcStride + (i >> 3) * kQcStride + (i & 7) * 16,
                        s_wrow[i >> 3] + 128 * st_abs + (i & 7) * 16);
            }
            if (tid < 64) qc_cp8(sm + (COLS + 64) * kQcStride + tid * 8, s_srow[tid] + 4 * st_abs);
        }
    };

    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        qc_commit();
    }

    float acc[4][CT][4] = {};
    float* const dxf = reinterpret_cast<float*>(sw_smem + NS * SB);
    float* const dwf = dxf + 4 * COLS;

    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = sw_smem + (st % NS) * SB;
        qc_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kQcStride;
        const __half* scs = reinterpret_cast<const __half*>(sm + (COLS + 64) * kQcStride);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] =
                (c < nc) ? __low2float(*reinterpret_cast<const __half2*>(xs + c * kQcStride + kb * 36)) : 0.0f;
        }
        for (int i = tid; i < 4 * 64; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();

        const int wrow_base = 32 * mat_id + 16 * rt;
        const float4 sga = *reinterpret_cast<const float4*>(dwf + (wrow_base + g) * 4);
        const float4 sgb = *reinterpret_cast<const float4*>(dwf + (wrow_base + g + 8) * 4);
        const uint8_t* wl = wsm + (wrow_base + (lane & 7) + ((lane >> 3) & 1) * 8) * kQcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0, a1, a2, a3;
            qc_ldsm4(a0, a1, a2, a3, wl + kb * 32);
            const float da = float4_at(sga, kb);
            const float db = float4_at(sgb, kb);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kQcStride + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                const float dx0 = dx.x, dx1 = dx.y;
                int d[4];
                qc_mma_s8(d, a0, a1, a2, a3, b0, b1);
                acc[kb][ct][0] = fmaf(__fmul_rn(da, dx0), static_cast<float>(d[0]), acc[kb][ct][0]);
                acc[kb][ct][1] = fmaf(__fmul_rn(da, dx1), static_cast<float>(d[1]), acc[kb][ct][1]);
                acc[kb][ct][2] = fmaf(__fmul_rn(db, dx0), static_cast<float>(d[2]), acc[kb][ct][2]);
                acc[kb][ct][3] = fmaf(__fmul_rn(db, dx1), static_cast<float>(d[3]), acc[kb][ct][3]);
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        qc_commit();
    }
    qc_wait<0>();
    __syncthreads();

    // Coalesced partial write via sw_smem: layout part[((sk * 2 + m) * ncols + col) * n_out + row0 + lane].
    float* const sg = reinterpret_cast<float*>(sw_smem);
    float* const su = sg + COLS * 32;
    float* const dst_smem = mat_id ? su : sg;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int lrow = 16 * rt + g + 8 * (q >> 1);
            const int col = 8 * ct + 2 * t + (q & 1);
            if (col < nc) {
                dst_smem[col * 32 + lrow] = __fadd_rn(__fadd_rn(acc[0][ct][q], acc[1][ct][q]),
                                                      __fadd_rn(acc[2][ct][q], acc[3][ct][q]));
            }
        }
    }
    __syncthreads();

    for (int idx = wp; idx < 2 * nc; idx += 4) {
        const int m = (idx >= nc) ? 1 : 0;
        const int col = m ? (idx - nc) : idx;
        const float* src = (m ? su : sg) + col * 32;
        const size_t dst_off =
            (static_cast<size_t>((sk * 2 + m) * ncols + (c0 + col)) * static_cast<size_t>(n_out)) +
            static_cast<size_t>(row0 + lane);
        part[dst_off] = src[lane];
    }
#else
    (void) gate_codes; (void) gate_scales; (void) up_codes; (void) up_scales;
    (void) x; (void) part; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// Split-K=4 epilogue: grid=(n_out>>5, ncols), block=32.
// Sums the 4 FP32 partials, applies gate_osc/up_osc, then runs the verbatim SwiGLU + clamp + Q8_1 quantization
// matching q8p_swiglu_q8_1_tc_kernel.
__global__ void __launch_bounds__(32)
q8p_swiglu_fsk4_epi_kernel(const float* part, Q81Block* out_q8,
                           float gate_osc, float up_osc, float clamp_limit,
                           int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int blk_idx = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_blk_out = n_out >> 5;
    if (blk_idx >= n_blk_out || col >= ncols) return;

    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    const size_t stride_sk = static_cast<size_t>(2 * ncols) * static_cast<size_t>(n_out);
    const size_t g_base = static_cast<size_t>(col) * static_cast<size_t>(n_out) + static_cast<size_t>(blk_idx * 32 + lane);
    const size_t u_base = static_cast<size_t>(ncols + col) * static_cast<size_t>(n_out) +
                          static_cast<size_t>(blk_idx * 32 + lane);

    const float g01 = __fadd_rn(part[g_base], part[g_base + stride_sk]);
    const float g23 = __fadd_rn(part[g_base + 2u * stride_sk], part[g_base + 3u * stride_sk]);
    float g_val = __fadd_rn(g01, g23);
    if (gate_osc != 1.0f) g_val = __fmul_rn(g_val, gate_osc);

    const float u01 = __fadd_rn(part[u_base], part[u_base + stride_sk]);
    const float u23 = __fadd_rn(part[u_base + 2u * stride_sk], part[u_base + 3u * stride_sk]);
    float u_val = __fadd_rn(u01, u23);
    if (up_osc != 1.0f) u_val = __fmul_rn(u_val, up_osc);

    const float gv = fminf(g_val, clamp_limit);
    const float uv = fminf(fmaxf(u_val, -clamp_limit), clamp_limit);
    const float h = gv / (1.0f + expf(-gv)) * uv;
    float amax = fabsf(h);
    float sum = h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(h, d, amax);
    Q81Block* dst = out_q8 + static_cast<size_t>(col) * static_cast<size_t>(n_blk_out) + blk_idx;
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
#else
    (void) part; (void) out_q8; (void) gate_osc; (void) up_osc; (void) clamp_limit;
    (void) n_out; (void) ncols;
#endif
}

inline bool ensure_q8p_fsk4_smem(int dev, int ct) noexcept {
    if (dev < 0 || dev >= 64) return false;
    if (ct == 1) {
        return opt_in_smem_once(dev, g_q8p_fsk4_8_ready, q8p_swiglu_fsk4_prod_kernel<1>, kSwiSmemBytes<1, 1>);
    }
    if (ct == 2) {
        return opt_in_smem_once(dev, g_q8p_fsk4_16_ready, q8p_swiglu_fsk4_prod_kernel<2>, kSwiSmemBytes<2, 1>);
    }
    return false;
}

inline bool try_launch_shexp_splitk(int dev, const int8_t* gc, const __half* gs, float gate_scale,
                                    const int8_t* uc, const __half* us, float up_scale,
                                    const Q81Block* xb, Q81Block* ob,
                                    int n_in, int n_out, int ncols, float clamp_limit, void* stream) {
    if (!strata::poly::cuda_low_cta_occ_enabled()) return false;
    if (ncols < 4 || ncols > kShexpSplitkMaxCols) return false;
    if (n_out <= 0 || n_out > kShexpSplitkMaxOut || (n_out & 31) != 0) return false;
    if (n_in < 1024 || (n_in & 511) != 0) return false;

    const int ct = (ncols <= 8) ? 1 : 2;
    if (!ensure_q8p_fsk4_smem(dev, ct)) return false;

    const cudaStream_t s = cs(stream);
    float* part = ensure_shexp_splitk_scratch(dev, s);
    if (!part) return false;

    const unsigned grid_y = static_cast<unsigned>(n_out >> 5);
    if (ct == 1) {
        strata::kernels::launch_pdl(q8p_swiglu_fsk4_prod_kernel<1>, dim3(1u, grid_y, kShexpSplitK), dim3(128),
                                    kSwiSmemBytes<1, 1>, s, gc, gs, uc, us, xb, part, n_in, n_out, ncols);
    } else {
        const unsigned grid_x = static_cast<unsigned>((ncols + 15) / 16);
        strata::kernels::launch_pdl(q8p_swiglu_fsk4_prod_kernel<2>, dim3(grid_x, grid_y, kShexpSplitK), dim3(128),
                                    kSwiSmemBytes<2, 1>, s, gc, gs, uc, us, xb, part, n_in, n_out, ncols);
    }
    strata::kernels::launch_pdl(q8p_swiglu_fsk4_epi_kernel, dim3(grid_y, static_cast<unsigned>(ncols)), dim3(32), 0,
                                s, part, ob, gate_scale, up_scale, clamp_limit, n_out, ncols);
    ck("mmvq_swiglu_q8_1_fsk4");
    return true;
}

inline void warm_shexp_splitk_impl(void* stream) noexcept {
    if (!strata::poly::cuda_low_cta_occ_enabled()) return;
    int dev = 0;
    DevCaps caps{};
    if (!get_dev_caps(dev, caps)) return;
    (void) ensure_q8p_fsk4_smem(dev, 1);
    (void) ensure_q8p_fsk4_smem(dev, 2);
    (void) ensure_shexp_splitk_scratch(dev, cs(stream));
}

inline void release_shexp_splitk_impl(void* stream) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);

    if (stream != nullptr) {
        const cudaStream_t key_s = cs(stream);
        for (int dev = 0; dev < 64; ++dev) {
            float* removed = nullptr;
            try {
                std::lock_guard<std::mutex> lk(g_shexp_splitk_mu);
                auto& slots = g_shexp_splitk_devs[dev].slots;
                for (auto it = slots.begin(); it != slots.end(); ++it) {
                    if (it->stream == key_s) {
                        removed = it->part;
                        slots.erase(it);
                        break;
                    }
                }
            } catch (...) {
                continue;
            }
            if (!removed) continue;
            if (cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaStreamSynchronize(key_s);
                (void) cudaFree(removed);
            }
        }
    } else {
        for (int dev = 0; dev < 64; ++dev) {
            std::vector<ShexpSplitkSlot> removed;
            try {
                std::lock_guard<std::mutex> lk(g_shexp_splitk_mu);
                if (!g_shexp_splitk_devs[dev].slots.empty()) {
                    removed.swap(g_shexp_splitk_devs[dev].slots);
                }
            } catch (...) {
                continue;
            }
            if (removed.empty()) continue;
            if (cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaDeviceSynchronize();
                for (const ShexpSplitkSlot& sl : removed) {
                    if (sl.part) (void) cudaFree(sl.part);
                }
            }
        }
    }

    if (have_orig && orig_dev >= 0) (void) cudaSetDevice(orig_dev);
    if (!pending) (void) cudaGetLastError();
}
