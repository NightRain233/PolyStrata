// src/poly/moe_nvfp4_fused_aux.cuh - W2-1 opt-in single-launch fused route<8> + wide grouper + 1-pass x2_quant
// for Blackwell sm_120a grouped MoE-NVFP4 (STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX=1, default OFF).
//
// Included inside `namespace strata::poly { namespace { ... } }` in moe_nvfp4_sm120.cu.
// Replaces 3 sequential auxiliary kernels (route_kernel<8> + nvfp4_moe_group_wide_kernel<BN> +
// nvfp4_x2_quant_128t_kernel) with a single PDL-enabled launch of grid = (1 + n_tok), block = 512:
//   - blockIdx.x == 0:        exact route_kernel<8> (16 warps, up to 2 tokens/warp) writing global ids/wts and
//                             s_ids[512] in SMEM, followed immediately by exact hot-first tiled grouping into
//                             WideGroups (0 global round-trip on ids!).
//   - blockIdx.x = 1..n_tok:  1-pass register-cached two-term NVFP4 activation quantization (1 sub-block/thread,
//                             CTA-uniform 512T max_abs reduction -> exact term16), 0-ULP bit-exact to
//                             nvfp4_x2_quant_128t_kernel.
//
// Preconditions enforced by caller (run_tc_path):
//   router_logits != nullptr, ids != nullptr, wts != nullptr,
//   1 <= n_expert <= 256, 1 <= n_used <= 16, 1 <= n_tok <= 32,
//   (n_embd % 16) == 0, 16 <= n_embd <= 4096.
#pragma once

template <int TILE_CN>
__global__ void __launch_bounds__(512)
nvfp4_fused_route_group_x2q_kernel(const float* router_logits, int n_expert, int n_used, int n_tok,
                                   int route_gate, float route_in_scale,
                                   const float* __restrict__ route_bias,
                                   const float* __restrict__ route_escale,
                                   bool route_norm, float route_w_scale, int route_bias_from_rank,
                                   int32_t* ids, float* wts, WideGroups* out,
                                   const float* x, uint8_t* xq, int n_embd) {
#ifdef STRATA_MOE_NVFP4_SM120_ARCH
    constexpr int PER = 8;
    constexpr int WARP = 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 0) {
        __shared__ uint32_t s_cnt[kFastHistExperts];
        __shared__ uint16_t s_base[kFastHistExperts];
        __shared__ int32_t s_ids[512];
        __shared__ uint16_t s_w_hot_ent[16];
        __shared__ uint16_t s_w_hot_tile[16];
        __shared__ uint16_t s_w_cold_ent[16];
        __shared__ uint16_t s_w_cold_tile[16];

        s_cnt[tid] = 0u;

        // Overlap SMEM zeroing above with the preceding router GEMM/GEMV; wait before reading router_logits.
        strata::kernels::pdl_wait();

        for (int row = warp; row < n_tok; row += 16) {
            const float* lg = router_logits + static_cast<size_t>(row) * static_cast<size_t>(n_expert);
            float p[PER], pick[PER];
            float mx = -INFINITY;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                p[k] = e < n_expert ? lg[e] * route_in_scale : -INFINITY;
                mx = fmaxf(mx, p[k]);
            }
            if (route_gate == 0) {
#pragma unroll
                for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                float sum_e = 0.0f;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    p[k] = (lane + k * WARP < n_expert) ? expf(p[k] - mx) : 0.0f;
                    sum_e += p[k];
                }
                const float inv = 1.0f / warp_sum_f32(sum_e);
#pragma unroll
                for (int k = 0; k < PER; ++k) p[k] *= inv;
            } else if (route_gate == 3) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = lane + k * WARP;
                    pick[k] = e < n_expert ? p[k] + (route_bias ? route_bias[e] : 0.0f) : -INFINITY;
                    p[k] = e < n_expert ? 1.0f / (1.0f + expf(-p[k])) : -INFINITY;
                }
            } else if (route_gate == 4) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = lane + k * WARP;
                    pick[k] = e < n_expert ? p[k] + (route_bias ? route_bias[e] : 0.0f) : -INFINITY;
                }
            } else if (route_gate == 5) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    if (lane + k * WARP < n_expert) {
                        p[k] = __fdiv_rn(1.0f, 1.0f + static_cast<float>(exp(-static_cast<double>(p[k]))));
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const float xv = p[k];
                    p[k] = route_gate == 1 ? 1.0f / (1.0f + expf(-xv))
                                           : sqrtf(xv > 20.0f ? xv : logf(1.0f + expf(xv)));
                }
            }
            if (route_gate != 3 && route_gate != 4) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = lane + k * WARP;
                    pick[k] = e < n_expert ? p[k] + (route_bias ? route_bias[e] : 0.0f) : -INFINITY;
                }
            }

            // Exact non-finite / -inf guard matching route_kernel<8> in kernels.cu.
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                if (e < n_expert) {
                    if (!(pick[k] > -INFINITY)) {
                        pick[k] = -FLT_MAX;
                        p[k] = route_gate == 4 ? -INFINITY : 0.0f;
                    } else if (route_gate == 4 && !isfinite(p[k])) {
                        p[k] = FLT_MAX;
                    }
                }
            }

            float sum = 0.0f, mine = 0.0f;
            int my_id = 0;
            const int k0 = (route_gate == 4 && route_bias_from_rank > 0)
                               ? (route_bias_from_rank < n_used ? route_bias_from_rank : n_used)
                               : 0;
            if (k0 > 0) {
                float raw_pick[PER];
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    const int e = lane + k * WARP;
                    raw_pick[k] = e < n_expert ? (p[k] > -INFINITY ? p[k] : -FLT_MAX) : -INFINITY;
                }
                for (int j = 0; j < n_used; ++j) {
                    float best = -INFINITY;
                    int at = n_expert;
                    if (j < k0) {
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            if (raw_pick[k] > best) best = raw_pick[k], at = lane + k * WARP;
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            if (pick[k] > best) best = pick[k], at = lane + k * WARP;
                        }
                    }
#pragma unroll
                    for (int o = WARP / 2; o > 0; o >>= 1) {
                        const float b = __shfl_xor_sync(0xffffffffu, best, o);
                        const int a = __shfl_xor_sync(0xffffffffu, at, o);
                        if (b > best || (b == best && a < at)) best = b, at = a;
                    }
                    if (at >= n_expert) at = j < n_expert ? j : 0;
                    float pw = -INFINITY;
                    if (at < n_expert) {
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            if (lane + k * WARP == at) pw = p[k], raw_pick[k] = -INFINITY, pick[k] = -INFINITY;
                        }
                        pw = __shfl_sync(0xffffffffu, pw, at & 31);
                    }
                    sum += pw;
                    if (lane == j) mine = pw, my_id = at;
                }
                if (k0 < n_used) {
                    float rem_v = (lane >= k0 && lane < n_used) ? mine : -INFINITY;
                    int rem_id = (lane >= k0 && lane < n_used) ? my_id : n_expert;
                    float out_v = mine;
                    int out_id = my_id;
                    for (int s = k0; s < n_used; ++s) {
                        float best = rem_v;
                        int at = rem_id;
#pragma unroll
                        for (int o = WARP / 2; o > 0; o >>= 1) {
                            const float b = __shfl_xor_sync(0xffffffffu, best, o);
                            const int a = __shfl_xor_sync(0xffffffffu, at, o);
                            if (b > best || (b == best && a < at)) best = b, at = a;
                        }
                        if (lane == s) out_v = best, out_id = at;
                        if (rem_id == at) rem_v = -INFINITY, rem_id = n_expert;
                    }
                    mine = out_v;
                    my_id = out_id;
                }
            } else {
                for (int j = 0; j < n_used; ++j) {
                    float best = -INFINITY;
                    int at = n_expert;
#pragma unroll
                    for (int k = 0; k < PER; ++k) {
                        if (pick[k] > best) best = pick[k], at = lane + k * WARP;
                    }
#pragma unroll
                    for (int o = WARP / 2; o > 0; o >>= 1) {
                        const float b = __shfl_xor_sync(0xffffffffu, best, o);
                        const int a = __shfl_xor_sync(0xffffffffu, at, o);
                        if (b > best || (b == best && a < at)) best = b, at = a;
                    }
                    if (at >= n_expert) at = j < n_expert ? j : 0;
                    float pw = route_gate == 4 ? -INFINITY : 0.0f;
                    if (at < n_expert) {
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            if (lane + k * WARP == at) pw = p[k], pick[k] = -INFINITY;
                        }
                        pw = __shfl_sync(0xffffffffu, pw, at & 31);
                        if (route_gate != 4 && !isfinite(pw)) pw = 0.0f;
                    }
                    sum += pw;
                    if (lane == j) mine = pw, my_id = at;
                }
            }

            if (route_gate == 4) {
                const bool ok = lane < n_used && my_id >= 0 && my_id < n_expert && isfinite(mine);
                float mx_c = ok ? mine : -INFINITY;
#pragma unroll
                for (int o = WARP / 2; o > 0; o >>= 1) mx_c = fmaxf(mx_c, __shfl_xor_sync(0xffffffffu, mx_c, o));
                const float wc = (ok && isfinite(mx_c)) ? expf(mine - mx_c) : 0.0f;
                mine = wc;
                sum = warp_sum_f32(wc);
            }

            if (lane < n_used) {
                const int slot = row * n_used + lane;
                int32_t out_id = 0;
                float out_w = 0.0f;
                if (my_id >= 0 && my_id < n_expert) {
                    float v = mine;
                    if (route_norm) {
                        if (route_gate == 5) v = __fdiv_rn(v, sum + 1e-20f);
                        else v /= fmaxf(sum, 6.103515625e-5f);
                    }
                    if (route_escale) v *= route_escale[my_id];
                    if (route_w_scale != 0.0f) v *= route_w_scale;
                    out_id = my_id;
                    out_w = v;
                }
                ids[slot] = out_id;
                wts[slot] = out_w;
                s_ids[slot] = out_id;
            }
        }
        __syncthreads();

        // Exact hot-first tiled grouping directly from s_ids[0..count-1] (count <= 512, every e in [0, n_expert) <= 255).
        const int count = n_tok * n_used;
        int32_t my_e = -1;
        uint16_t my_off = 0u;
        if (tid < count) {
            my_e = s_ids[tid];
            my_off = static_cast<uint16_t>(atomicAdd(&s_cnt[my_e], 1u));
        }
        __syncthreads();

        const uint32_t c = s_cnt[tid];
        const uint32_t nt = (c + static_cast<uint32_t>(TILE_CN - 1)) / static_cast<uint32_t>(TILE_CN);
        const bool is_hot = (c >= static_cast<uint32_t>(TILE_CN));
        const bool is_cold = (c > 0u && c < static_cast<uint32_t>(TILE_CN));

        const uint32_t c_hot = is_hot ? c : 0u;
        const uint32_t nt_hot = is_hot ? nt : 0u;
        const uint32_t c_cold = is_cold ? c : 0u;
        const uint32_t nt_cold = is_cold ? 1u : 0u;

        const uint32_t inc_hot_ent = warp_scan_inc_u32<32>(c_hot, lane);
        const uint32_t inc_hot_tile = warp_scan_inc_u32<32>(nt_hot, lane);
        const uint32_t inc_cold_ent = warp_scan_inc_u32<32>(c_cold, lane);
        const uint32_t inc_cold_tile = warp_scan_inc_u32<32>(nt_cold, lane);

        if (lane == 31) {
            s_w_hot_ent[warp] = static_cast<uint16_t>(inc_hot_ent);
            s_w_hot_tile[warp] = static_cast<uint16_t>(inc_hot_tile);
            s_w_cold_ent[warp] = static_cast<uint16_t>(inc_cold_ent);
            s_w_cold_tile[warp] = static_cast<uint16_t>(inc_cold_tile);
        }
        __syncthreads();

        if (warp == 0) {
            const uint32_t w_he = (lane < 16) ? static_cast<uint32_t>(s_w_hot_ent[lane]) : 0u;
            const uint32_t w_ht = (lane < 16) ? static_cast<uint32_t>(s_w_hot_tile[lane]) : 0u;
            const uint32_t w_ce = (lane < 16) ? static_cast<uint32_t>(s_w_cold_ent[lane]) : 0u;
            const uint32_t w_ct = (lane < 16) ? static_cast<uint32_t>(s_w_cold_tile[lane]) : 0u;

            const uint32_t p_he = warp_scan_inc_u32<16>(w_he, lane);
            const uint32_t p_ht = warp_scan_inc_u32<16>(w_ht, lane);
            const uint32_t p_ce = warp_scan_inc_u32<16>(w_ce, lane);
            const uint32_t p_ct = warp_scan_inc_u32<16>(w_ct, lane);

            if (lane < 16) {
                s_w_hot_ent[lane] = static_cast<uint16_t>(p_he);
                s_w_hot_tile[lane] = static_cast<uint16_t>(p_ht);
                s_w_cold_ent[lane] = static_cast<uint16_t>(p_ce);
                s_w_cold_tile[lane] = static_cast<uint16_t>(p_ct);
            }
        }
        __syncthreads();

        const uint32_t tot_hot_ent = static_cast<uint32_t>(s_w_hot_ent[15]);
        const uint32_t tot_hot_tiles = static_cast<uint32_t>(s_w_hot_tile[15]);

        if (is_hot) {
            const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_hot_ent[warp - 1]) : 0u;
            const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_hot_tile[warp - 1]) : 0u;
            const uint32_t base_ent_hot = w_base_ent + (inc_hot_ent - c_hot);
            const uint32_t base_tile_hot = w_base_tile + (inc_hot_tile - nt_hot);
            s_base[tid] = static_cast<uint16_t>(base_ent_hot);
            for (uint32_t t = 0u; t < nt; ++t) {
                out->grp_expert[base_tile_hot + t] = static_cast<int32_t>(tid);
                out->grp_start[base_tile_hot + t] =
                    static_cast<uint16_t>(base_ent_hot + t * static_cast<uint32_t>(TILE_CN));
            }
        } else if (is_cold) {
            const uint32_t w_base_ent = (warp > 0) ? static_cast<uint32_t>(s_w_cold_ent[warp - 1]) : 0u;
            const uint32_t w_base_tile = (warp > 0) ? static_cast<uint32_t>(s_w_cold_tile[warp - 1]) : 0u;
            const uint32_t base_ent_cold = w_base_ent + (inc_cold_ent - c_cold);
            const uint32_t base_tile_cold = w_base_tile + (inc_cold_tile - nt_cold);
            const uint32_t ent_pos = tot_hot_ent + base_ent_cold;
            s_base[tid] = static_cast<uint16_t>(ent_pos);
            out->grp_expert[tot_hot_tiles + base_tile_cold] = static_cast<int32_t>(tid);
            out->grp_start[tot_hot_tiles + base_tile_cold] = static_cast<uint16_t>(ent_pos);
        }

        if (tid == 511) {
            const uint32_t tot_tiles = tot_hot_tiles + static_cast<uint32_t>(s_w_cold_tile[15]);
            out->grp_start[tot_tiles] = static_cast<uint16_t>(count);
            out->n_groups = static_cast<int32_t>(tot_tiles);
            out->n_entries = count;
        }
        __syncthreads();

        if (tid < count) {
            const uint32_t pos = static_cast<uint32_t>(s_base[my_e]) + static_cast<uint32_t>(my_off);
            out->ent_slot[pos] = static_cast<uint16_t>(tid);
            out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
            out->ent_expert[pos] = my_e;
        }
        strata::kernels::pdl_trigger();
    } else {
        // blockIdx.x = 1..n_tok: 1-pass register-cached two-term NVFP4 activation quant (n_sub <= 256 <= 512).
        const int r = static_cast<int>(blockIdx.x) - 1;
        if (r >= n_tok) return;

        strata::kernels::pdl_wait();

        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        const int n_sub = n_embd >> 4;
        float v[16];
        float m = 0.0f;
        if (tid < n_sub) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 t = reinterpret_cast<const float4*>(xr + 16 * tid)[q];
                v[4 * q + 0] = t.x;
                v[4 * q + 1] = t.y;
                v[4 * q + 2] = t.z;
                v[4 * q + 3] = t.w;
                m = max_abs(max_abs(max_abs(max_abs(m, t.x), t.y), t.z), t.w);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));

        __shared__ float s_wmax[16];
        if (lane == 0) s_wmax[warp] = m;
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < 16) ? s_wmax[lane] : 0.0f;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) wm = max_abs(wm, __shfl_xor_sync(0xffffffffu, wm, o));
            if (lane == 0) {
                const float g = row_scale(wm);
                s_wmax[0] = g;
                reinterpret_cast<float*>(xq + static_cast<size_t>(n_tok) * row_bytes(n_embd))[r] = g;
            }
        }
        __syncthreads();

        const float g = s_wmax[0];
        if (tid < n_sub) {
            uint8_t* row = xq + static_cast<size_t>(r) * row_bytes(n_embd);
            uint8_t* pair = row + static_cast<size_t>(tid >> 2) * kPairBytes;
            const int sub = tid & 3;
#pragma unroll
            for (int term = 0; term < 2; ++term) {
                uint8_t d = 0;
                uint32_t q32[2] = {0u, 0u};
                if (g > 0.0f) term16(v, g, d, reinterpret_cast<uint8_t*>(q32));
                uint8_t* blk = pair + term * kBlockBytes;
                blk[sub] = d;
                reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[0] = q32[0];
                reinterpret_cast<uint32_t*>(blk + 4 + 8 * sub)[1] = q32[1];
            }
        }
        strata::kernels::pdl_trigger();
    }
#else
    (void) router_logits; (void) n_expert; (void) n_used; (void) n_tok;
    (void) route_gate; (void) route_in_scale; (void) route_bias; (void) route_escale;
    (void) route_norm; (void) route_w_scale; (void) route_bias_from_rank;
    (void) ids; (void) wts; (void) out; (void) x; (void) xq; (void) n_embd;
#endif
}
