// metal/src/poly/router_a10.metal - Apple10 Metal 4 Router + Shared-Expert Gate and Fused Route+Group:
//   - poly_a10_router_shgate_{bf16,f32}: COOP_K4 matmul2d<16, 16, 32> (K_SG=4, 128 threads/TG)
//     BF16/F32 router with single-dispatch atomic Cross-TG Split-K (coherent(device) part_sk +
//     tile_arrive) and optional fused FP32 shared-expert gate dot in 1 dispatch.
//   - poly_a10_route_group_desc_v2: O(1)-per-thread 3-barrier bitmap counting-sort 1-TG 256-thread
//     fused top-K softmax routing + descending-m MmvqIdsGroup builder (ascending expert_id tie-break).
//   - poly_a10_route_group_desc_v3_{r16,r32}: 1-warp-per-row bitmap counting-sort variant (opt-in).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct RouterA10Args {
    device const void* w_gate;               // BF16 (ushort) or F32 (float) [n_expert, n_embd]
    device const float* w_sh_gate;           // F32 [n_embd], nullable
    device half* x_h;                        // FP16 [rows, n_embd]
    device const float* xn;                  // F32 [rows, n_embd], nullable (used for w_sh_gate)
    device float* rl_out;                    // F32 [rows, n_expert]
    device float* sg_out;                    // F32 [rows], nullable
    coherent(device) device float* part_sk;  // F32 [n_tiles, sk, 256], nullable when sk == 1
    device atomic_uint* tile_arrive;         // uint32 [n_tiles], nullable when sk == 1
    int n_embd;
    int n_expert;
    int rows;
    int sk;
};
static_assert(sizeof(RouterA10Args) == 80, "RouterA10Args size mismatch");

struct RouterA10RouteGroupArgs {
    device const float* logits;              // F32 [rows, experts]
    device int* ids;                         // int32 [rows, used]
    device float* weights;                   // F32 [rows, used]
    device MmvqIdsGroup* grp;                // 3080-byte MmvqIdsGroup
    device uint* chained_ind;                // uint32[3] chained grid OR uint32[8] sep GU/DN grids, nullable
    int experts;
    int used;
    int rows;
    float in_scale;
    float w_scale;
    uint chained_slots;
    uint ind_gu_tiles;
    uint ind_dn_tiles;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(RouterA10RouteGroupArgs) == 80, "RouterA10RouteGroupArgs size mismatch");

static inline void router_a10_write_chained_ind(constant RouterA10RouteGroupArgs& a, int ng) {
    if (a.chained_ind != nullptr) {
        if (a.ind_gu_tiles > 0u && a.ind_dn_tiles > 0u) {
            const uint g = uint(max(ng, 0));
            a.chained_ind[0] = a.ind_gu_tiles;
            a.chained_ind[1] = g;
            a.chained_ind[2] = 1u;
            a.chained_ind[3] = 0u;
            a.chained_ind[4] = a.ind_dn_tiles;
            a.chained_ind[5] = g;
            a.chained_ind[6] = 1u;
            a.chained_ind[7] = 0u;
        } else if (a.chained_slots > 0u) {
            a.chained_ind[0] = uint(max(ng, 0));
            a.chained_ind[1] = a.chained_slots;
            a.chained_ind[2] = 1u;
        }
    }
}

static inline half4 router_a10_load_h4_bf16(device const ushort* row_ptr, int k) {
    const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(row_ptr + k));
    const float4 f = as_type<float4>(uint4(u) << 16u);
    return half4(clamp(f, -65504.0f, 65504.0f));
}

static inline half4 router_a10_load_h4_f32(device const float* row_ptr, int k) {
    const float4 f = float4(*reinterpret_cast<device const packed_float4*>(row_ptr + k));
    return half4(clamp(f, -65504.0f, 65504.0f));
}

template <bool IS_BF16>
static inline half4 router_a10_load_h4(device const void* w_gate, int n_embd, int n_col, int k) {
    if constexpr (IS_BF16) {
        device const ushort* row_ptr = static_cast<device const ushort*>(w_gate) + ulong(n_col) * ulong(n_embd);
        return router_a10_load_h4_bf16(row_ptr, k);
    } else {
        device const float* row_ptr = static_cast<device const float*>(w_gate) + ulong(n_col) * ulong(n_embd);
        return router_a10_load_h4_f32(row_ptr, k);
    }
}

// ---- Kernel 1: COOP_K4 matmul2d<16, 16, 32> BF16/F32 Router + Atomic Split-K + Shared-Expert Gate ----
// Grid: {ceil(n_expert / 16) + (has_sh ? 1 : 0), sk, 1}, Threads: 128 (K_SG = 4).
template <bool IS_BF16>
kernel void poly_a10_router_shgate(constant RouterA10Args& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 4;

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint last_arrived;

    const uint tid = uint(sg) * 32u + uint(lane);
    const int n_tiles = (a.n_expert + TN - 1) >> 4;

    // Extra TG (tg.x == n_tiles, tg.y == 0, tg.z == 0) computes the shared-expert scalar gate dot across all rows.
    if (int(tg.x) == n_tiles) {
        if (tg.y != 0u || tg.z != 0u || a.w_sh_gate == nullptr || a.sg_out == nullptr) return;
        const int n4 = a.n_embd >> 2;
        device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(a.w_sh_gate);
        for (int r0 = 0; r0 < a.rows; r0 += 16) {
            const int rm = min(16, a.rows - r0);
            if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            float acc[16];
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            if (a.xn != nullptr) {
                device const packed_float4* x4 =
                    reinterpret_cast<device const packed_float4*>(a.xn) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            } else {
                device const half4* x4h =
                    reinterpret_cast<device const half4*>(a.x_h) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4h[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            }

            for (int r = 0; r < rm; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u) red[0][r * 4 + int(sg)] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < rm) {
                const int base = int(tid) * 4;
                a.sg_out[r0 + int(tid)] =
                    (red[0][base] + red[0][base + 1]) + (red[0][base + 2] + red[0][base + 3]);
            }
        }
        return;
    }

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.n_expert) return;

    const int m_tile = int(tg.z);
    const int r0 = m_tile * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    const int total_splits = a.sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int n_k32 = a.n_embd >> 5;
    const int k_start = ((split_id * n_k32) / total_splits) << 5;
    const int k_end = (((split_id + 1) * n_k32) / total_splits) << 5;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.x_h + ulong(r0) * ulong(a.n_embd), dextents<int32_t, 2>(a.n_embd, tile_rows));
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
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < a.n_expert);
        const bool v1 = (ncol1 < a.n_expert);

        if constexpr (IS_BF16) {
            device const ushort* w_base = static_cast<device const ushort*>(a.w_gate);
            device const ushort* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const ushort* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        } else {
            device const float* w_base = static_cast<device const float*>(a.w_gate);
            device const float* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const float* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < a.n_expert) {
                    w0 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0]);
                    w1 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0] + 16);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = tile_rows * TN;
    if (a.sk == 1) {
        for (int it = int(tid); it < tot_el; it += 128) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.n_expert) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                a.rl_out[ulong(r0 + r) * ulong(a.n_expert) + ulong(n0 + f)] = sum;
            }
        }
        return;
    }

    // Single-dispatch Cross-TG Split-K reduction via coherent(device) part_sk and atomic tile_arrive.
    const uint sk_tile_idx = tg.z * uint(n_tiles) + tg.x;
    const ulong tile_base = ulong(sk_tile_idx) * ulong(a.sk) * 256ul;
    const ulong my_part = tile_base + ulong(tg.y) * 256ul;
    for (int it = int(tid); it < tot_el; it += 128) {
        const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        a.part_sk[my_part + ulong(it)] = sum;
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&a.tile_arrive[sk_tile_idx], 1u, memory_order_relaxed);
        last_arrived = (prev == uint(a.sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last_arrived == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int it = int(tid); it < tot_el; it += 128) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.n_expert) {
            float tot = a.part_sk[tile_base + ulong(it)];
            for (int s = 1; s < a.sk; ++s) {
                tot += a.part_sk[tile_base + ulong(s) * 256ul + ulong(it)];
            }
            a.rl_out[ulong(r0 + r) * ulong(a.n_expert) + ulong(n0 + f)] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0u) {
        atomic_store_explicit(&a.tile_arrive[sk_tile_idx], 0u, memory_order_relaxed);
    }
}

template [[host_name("poly_a10_router_shgate_bf16")]]
kernel decltype(poly_a10_router_shgate<true>) poly_a10_router_shgate<true>;
template [[host_name("poly_a10_router_shgate_f32")]]
kernel decltype(poly_a10_router_shgate<false>) poly_a10_router_shgate<false>;

// Bitwise finiteness check immune to Metal fast_math.
static inline bool router_a10_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

// ---- Kernel 2: O(1)-Per-Thread 3-Barrier Bitmap Counting-Sort Fused Route + Descending-m Group ----
// Grid: {1, 1, 1}, Threads: 256 (8 warps).
// Supports experts in [1, 256], used in [1, 32], rows in [1, 32], rows * used <= 256.
// Zero O(N^2) loops on normal path; exact overflow fallback if any expert multiplicity exceeds 32.
kernel void poly_a10_route_group_desc_v2(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint s_e_slots[256][8];  // 8192 B: bit (slot & 31) in word (slot >> 5) for expert e
    threadgroup atomic_uint s_bit[33][8];       // 1056 B: bit (e & 31) in word (e >> 5) for multiplicity c in [1..32]
    threadgroup int s_grp_off[33];              //  132 B
    threadgroup int s_mem_off[33];              //  132 B
    threadgroup atomic_uint s_overflow;         //    4 B

    // Init TGSM bitmaps (100% coalesced across all 256 threads).
#pragma clang loop unroll(full)
    for (int w = 0; w < 8; ++w) {
        atomic_store_explicit(&s_e_slots[tid][w], 0u, memory_order_relaxed);
    }
    atomic_store_explicit(&s_bit[tid >> 3][tid & 7u], 0u, memory_order_relaxed);
    if (tid < 8u) {
        atomic_store_explicit(&s_bit[32][tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_overflow, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 0

    // Phase A: 8 warps route rows [0..rows-1] in parallel, writing d_ids, d_wts, and setting s_e_slots bits.
    for (int row = int(sg); row < a.rows; row += 8) {
        float p[8], pick[8];
        float mx = -INFINITY;
        device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
            mx = max(mx, p[k]);
        }
        bool bad = false;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
        }

        if (!simd_any(bad)) {
            mx = simd_max(mx);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                const float d = (e < a.experts) ? (p[k] - mx) : -INFINITY;
                p[k] = d;
                pick[k] = (e < a.experts) ? max(d, -104.0f) : -INFINITY;
            }
            float mine = -INFINITY;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = -INFINITY;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = -INFINITY;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts;
            const float w = ok ? exp(mine) : 0.0f;
            const float sum_w = simd_sum(w);
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = w / max(sum_w, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        } else {
            // Non-finite fallback matching poly_route_32_8 (gate == 0, norm != 0, no bias/escale).
            mx = simd_max(mx);
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] *= inv;
                pick[k] = e < a.experts ? p[k] : -INFINITY;
                if (e < a.experts && !(pick[k] > -INFINITY)) {
                    pick[k] = -FLT_MAX;
                    p[k] = 0.0f;
                }
            }
            float wsum = 0.0f, mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = 0.0f;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = 0.0f;
                } else if (!isfinite(bp)) {
                    bp = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                wsum += bp;
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = mine / max(wsum, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 1

    // Phase B1: 1 thread per expert e = tid computes exact multiplicity c via 8 popcounts.
    uint m[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    int c = 0;
    if (int(tid) < a.experts) {
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            m[w] = atomic_load_explicit(&s_e_slots[tid][w], memory_order_relaxed);
            c += int(popcount(m[w]));
        }
        if (c > 32) {
            atomic_store_explicit(&s_overflow, 1u, memory_order_relaxed);
        } else if (c > 0) {
            atomic_fetch_or_explicit(&s_bit[c][sg], 1u << lane, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 2

    // Safety fallback for pathological c > 32: exact descending-c, ascending-e rank directly from m[0..7].
    if (atomic_load_explicit(&s_overflow, memory_order_relaxed) != 0u) {
        atomic_store_explicit(&s_e_slots[tid][0], uint(c), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device MmvqIdsGroup* g = a.grp;
        if (tid == 0u) {
            int ng = 0;
            int tot = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > 0) {
                    ++ng;
                    tot += c2;
                }
            }
            g->n_groups = ng;
            g->start[ng] = tot;
            router_a10_write_chained_ind(a, ng);
        }
        if (c > 0) {
            int rank = 0;
            int mem_off = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > c || (c2 == c && e2 < int(tid))) {
                    ++rank;
                    mem_off += c2;
                }
            }
            g->expert_id[rank] = int(tid);
            g->start[rank] = mem_off;
            int out_p = mem_off;
#pragma clang loop unroll(full)
            for (int w = 0; w < 8; ++w) {
                uint bits = m[w];
                while (bits != 0u) {
                    const uint b = ctz(bits);
                    g->member[out_p++] = (w << 5) + int(b);
                    bits &= (bits - 1u);
                }
            }
        }
        return;
    }

    // Phase B2 (Warp 0 only): prefix sums over descending multiplicity mc = 32..1 (lane 0..31).
    if (sg == 0u) {
        const int mc = 32 - int(lane);
        int cnt_g = 0;
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            cnt_g += int(popcount(atomic_load_explicit(&s_bit[mc][w], memory_order_relaxed)));
        }
        const int cnt_m = cnt_g * mc;
        const int g_off = simd_prefix_exclusive_sum(cnt_g);
        const int m_off = simd_prefix_exclusive_sum(cnt_m);
        s_grp_off[mc] = g_off;
        s_mem_off[mc] = m_off;
        if (lane == 31u) {
            const int ng = g_off + cnt_g;
            a.grp->n_groups = ng;
            a.grp->start[ng] = m_off + cnt_m;
            router_a10_write_chained_ind(a, ng);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 3

    // Phase B3: 1 thread per active expert e = tid computes exact rank within multiplicity c and emits ascending slots.
    if (c > 0) {
        const uint my_word = atomic_load_explicit(&s_bit[c][sg], memory_order_relaxed);
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        int rank_c = int(popcount(my_word & low_mask));
        for (uint s0 = 0u; s0 < sg; ++s0) {
            rank_c += int(popcount(atomic_load_explicit(&s_bit[c][s0], memory_order_relaxed)));
        }
        const int sorted_g = s_grp_off[c] + rank_c;
        const int base_off = s_mem_off[c] + rank_c * c;
        device MmvqIdsGroup* g = a.grp;
        g->expert_id[sorted_g] = int(tid);
        g->start[sorted_g] = base_off;
        int out_p = base_off;
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            uint bits = m[w];
            while (bits != 0u) {
                const uint b = ctz(bits);
                g->member[out_p++] = (w << 5) + int(b);
                bits &= (bits - 1u);
            }
        }
    }
}

// Finite-row top-K softmax helper for poly_a10_route_group_desc_v3.
// When VEC4_256 is true, lane L holds experts [4L..4L+3] and [128+4L..128+4L+3] (strictly ascending)
// so winning expert `at` maps to owning lane `(at >> 2) & 31` with zero bounds checks.
template <bool VEC4_256>
static inline void router_a10_route_row_finite_v3(thread float p[8], float mx, const int experts,
                                                  const int used, const float w_scale,
                                                  const uint lane, thread int& out_id,
                                                  thread float& out_w) {
    const int exp_lim = VEC4_256 ? 256 : experts;
    const int e_base = VEC4_256 ? int(lane * 4u) : int(lane);
    float pick[8];
    mx = simd_max(mx);
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int e = VEC4_256 ? (e_base + ((k & 4) << 5) + (k & 3)) : (e_base + 32 * k);
        const float d = VEC4_256 ? (p[k] - mx) : ((e < exp_lim) ? (p[k] - mx) : -INFINITY);
        p[k] = d;
        pick[k] = VEC4_256 ? max(d, -104.0f) : ((e < exp_lim) ? max(d, -104.0f) : -INFINITY);
    }
    float best_v = -INFINITY, best_p = -INFINITY;
    int best_e = exp_lim;
    int best_k = -1;
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        if (pick[k] > best_v) {
            best_v = pick[k];
            best_e = VEC4_256 ? (e_base + ((k & 4) << 5) + (k & 3)) : (e_base + 32 * k);
            best_p = p[k];
            best_k = k;
        }
    }
    float mine = -INFINITY;
    int my_id = 0;
    for (int j = 0; j < used; ++j) {
        const float gmax = simd_max(best_v);
        const int gid = simd_min(best_v == gmax ? best_e : exp_lim);
        int at = gid;
        float bp = -INFINITY;
        if (at >= exp_lim) {
            at = j < exp_lim ? j : 0;
            bp = -INFINITY;
        } else {
            const ushort src_lane = VEC4_256 ? ushort((at >> 2) & 31u) : ushort(at & 31);
            bp = simd_broadcast(best_p, src_lane);
        }
        if (best_e == at && best_k >= 0) {
            pick[best_k] = -INFINITY;
            best_v = -INFINITY;
            best_p = -INFINITY;
            best_e = exp_lim;
            best_k = -1;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                if (pick[k] > best_v) {
                    best_v = pick[k];
                    best_e = VEC4_256 ? (e_base + ((k & 4) << 5) + (k & 3)) : (e_base + 32 * k);
                    best_p = p[k];
                    best_k = k;
                }
            }
        }
        if (int(lane) == j) { mine = bp; my_id = at; }
    }
    const bool ok = int(lane) < used && my_id >= 0 && my_id < exp_lim;
    const float w = ok ? exp(mine) : 0.0f;
    const float sum_w = simd_sum(w);
    if (int(lane) < used) {
        if (my_id < 0 || my_id >= exp_lim) {
            out_id = 0;
            out_w = 0.0f;
        } else {
            out_id = my_id;
            out_w = w / max(sum_w, 6.103515625e-5f);
            if (w_scale != 0.0f) out_w *= w_scale;
        }
    }
}

// ---- Kernel 4: 1-Warp-Per-Row Bitmap Counting-Sort Fused Route + Descending-m Group (v3, opt-in) ----
// Grid: {1, 1, 1}, Threads: MAX_C * 32 (256 for r8 / 512 for r16 / 1024 for r32).
// Bit-exact with poly_a10_route_group_desc_v2; eliminates row loop and 5-step shuffle_xor.
template <int NW, int MAX_C>
kernel void poly_a10_route_group_desc_v3(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = MAX_C * 32;
    // Word-major [NW][256] avoids 4-way TGSM bank conflicts during init & Phase B1.
    threadgroup atomic_uint s_e_slots[NW][256];   // 2048 B (r8) / 4096 B (r16) / 8192 B (r32)
    // Stride-9 padding avoids 4-way TGSM bank conflicts in Phase B2 (warp 0).
    threadgroup atomic_uint s_bit[MAX_C + 1][9];
    threadgroup int s_grp_off[MAX_C + 1];
    threadgroup int s_mem_off[MAX_C + 1];
    threadgroup atomic_uint s_overflow;

    // Init TGSM bitmaps: 2 coalesced bank-free stores per thread for (NW=2,256), (NW=4,512), (NW=8,1024).
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const uint idx = tid + uint(i * NTH);
        atomic_store_explicit(&s_e_slots[idx >> 8][idx & 255u], 0u, memory_order_relaxed);
    }
    if (tid < uint((MAX_C + 1) * 8)) {
        atomic_store_explicit(&s_bit[tid >> 3][tid & 7u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_overflow, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 0

    // Phase A: 1 warp per row (no row loop).
    if (int(sg) < a.rows) {
        const int row = int(sg);
        float p[8];
        float mx = -INFINITY;
        device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
        const bool vec4_256 = (a.experts == 256);
        bool bad = false;
        if (vec4_256) {
            const float4 v0 = float4(*reinterpret_cast<device const packed_float4*>(row_logits + lane * 4u)) * a.in_scale;
            const float4 v1 = float4(*reinterpret_cast<device const packed_float4*>(row_logits + 128u + lane * 4u)) * a.in_scale;
            p[0] = v0.x; p[1] = v0.y; p[2] = v0.z; p[3] = v0.w;
            p[4] = v1.x; p[5] = v1.y; p[6] = v1.z; p[7] = v1.w;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                mx = max(mx, p[k]);
                if (!router_a10_is_finite_bits(p[k])) bad = true;
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
                mx = max(mx, p[k]);
                if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
            }
        }

        if (!simd_any(bad)) {
            int out_id = 0;
            float out_w = 0.0f;
            if (vec4_256) {
                router_a10_route_row_finite_v3<true>(p, mx, 256, a.used, a.w_scale, lane, out_id, out_w);
            } else {
                router_a10_route_row_finite_v3<false>(p, mx, a.experts, a.used, a.w_scale, lane, out_id, out_w);
            }
            if (int(lane) < a.used) {
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[slot >> 5][out_id],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        } else {
            // Non-finite fallback matching poly_a10_route_group_desc_v2 verbatim.
            // Reload in scalar e = lane + 32 * k order when vec4_256 so simd_sum(sum)
            // rounding order stays bit-exact with v2 even on mixed finite + non-finite rows.
            float pick[8];
            if (vec4_256) {
                mx = -INFINITY;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    const int e = int(lane) + 32 * k;
                    p[k] = row_logits[e] * a.in_scale;
                    mx = max(mx, p[k]);
                }
            }
            mx = simd_max(mx);
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] *= inv;
                pick[k] = e < a.experts ? p[k] : -INFINITY;
                if (e < a.experts && !(pick[k] > -INFINITY)) {
                    pick[k] = -FLT_MAX;
                    p[k] = 0.0f;
                }
            }
            float wsum = 0.0f, mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = 0.0f;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = 0.0f;
                } else if (!isfinite(bp)) {
                    bp = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                wsum += bp;
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = mine / max(wsum, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[slot >> 5][out_id],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 1

    // Phase B1: 1 thread per expert e = tid computes exact multiplicity c via NW popcounts.
    uint m[NW];
#pragma clang loop unroll(full)
    for (int w = 0; w < NW; ++w) m[w] = 0u;
    int c = 0;
    if (int(tid) < a.experts) {
#pragma clang loop unroll(full)
        for (int w = 0; w < NW; ++w) {
            m[w] = atomic_load_explicit(&s_e_slots[w][tid], memory_order_relaxed);
            c += int(popcount(m[w]));
        }
        if (c > MAX_C) {
            atomic_store_explicit(&s_overflow, 1u, memory_order_relaxed);
        } else if (c > 0) {
            atomic_fetch_or_explicit(&s_bit[c][sg], 1u << lane, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 2

    // Safety fallback for pathological c > MAX_C: exact descending-c, ascending-e rank directly from m[0..NW-1].
    if (atomic_load_explicit(&s_overflow, memory_order_relaxed) != 0u) {
        if (int(tid) < a.experts) {
            atomic_store_explicit(&s_e_slots[0][tid], uint(c), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device MmvqIdsGroup* g = a.grp;
        if (tid == 0u) {
            int ng = 0;
            int tot = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[0][e2], memory_order_relaxed));
                if (c2 > 0) {
                    ++ng;
                    tot += c2;
                }
            }
            g->n_groups = ng;
            g->start[ng] = tot;
            router_a10_write_chained_ind(a, ng);
        }
        if (c > 0) {
            int rank = 0;
            int mem_off = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[0][e2], memory_order_relaxed));
                if (c2 > c || (c2 == c && e2 < int(tid))) {
                    ++rank;
                    mem_off += c2;
                }
            }
            g->expert_id[rank] = int(tid);
            g->start[rank] = mem_off;
            int out_p = mem_off;
#pragma clang loop unroll(full)
            for (int w = 0; w < NW; ++w) {
                uint bits = m[w];
                while (bits != 0u) {
                    const uint b = ctz(bits);
                    g->member[out_p++] = (w << 5) + int(b);
                    bits &= (bits - 1u);
                }
            }
        }
        return;
    }

    // Phase B2 (Warp 0 only): prefix sums over descending multiplicity mc = MAX_C..1.
    if (sg == 0u) {
        const int mc = MAX_C - int(lane);
        int cnt_g = 0;
        if (mc >= 1) {
#pragma clang loop unroll(full)
            for (int w = 0; w < 8; ++w) {
                cnt_g += int(popcount(atomic_load_explicit(&s_bit[mc][w], memory_order_relaxed)));
            }
        }
        const int cnt_m = cnt_g * max(mc, 0);
        const int g_off = simd_prefix_exclusive_sum(cnt_g);
        const int m_off = simd_prefix_exclusive_sum(cnt_m);
        if (mc >= 1) {
            s_grp_off[mc] = g_off;
            s_mem_off[mc] = m_off;
            if (int(lane) == MAX_C - 1) {
                const int ng = g_off + cnt_g;
                a.grp->n_groups = ng;
                a.grp->start[ng] = m_off + cnt_m;
                router_a10_write_chained_ind(a, ng);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 3

    // Phase B3: 1 thread per active expert e = tid computes exact rank within multiplicity c and emits ascending slots.
    if (c > 0) {
        const uint my_word = atomic_load_explicit(&s_bit[c][sg], memory_order_relaxed);
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        int rank_c = int(popcount(my_word & low_mask));
        for (uint s0 = 0u; s0 < sg; ++s0) {
            rank_c += int(popcount(atomic_load_explicit(&s_bit[c][s0], memory_order_relaxed)));
        }
        const int sorted_g = s_grp_off[c] + rank_c;
        const int base_off = s_mem_off[c] + rank_c * c;
        device MmvqIdsGroup* g = a.grp;
        g->expert_id[sorted_g] = int(tid);
        g->start[sorted_g] = base_off;
        int out_p = base_off;
#pragma clang loop unroll(full)
        for (int w = 0; w < NW; ++w) {
            uint bits = m[w];
            while (bits != 0u) {
                const uint b = ctz(bits);
                g->member[out_p++] = (w << 5) + int(b);
                bits &= (bits - 1u);
            }
        }
    }
}

// ---- Kernel 5: Single-Warp 0-TGSM 0-Barrier Fused Route + Group for rows == 1 (v4_r1) ----
// Grid: {1, 1, 1}, Threads: 32 (1 simdgroup). Precondition: rows == 1, 1 <= used <= min(32, experts <= 256).
// All a.used selected experts are strictly distinct (multiplicity c == 1), so grouping reduces to
// ascending-id rank within the single warp with zero threadgroup memory and zero barriers.
kernel void poly_a10_route_group_desc_v4_r1(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    float p[8], pick[8];
    float mx = -INFINITY;
    device const float* row_logits = a.logits;
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int e = int(lane) + 32 * k;
        p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
        mx = max(mx, p[k]);
    }
    bool bad = false;
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int e = int(lane) + 32 * k;
        if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
    }

    int out_id = 0;
    float out_w = 0.0f;
    if (!simd_any(bad)) {
        mx = simd_max(mx);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            const float d = (e < a.experts) ? (p[k] - mx) : -INFINITY;
            p[k] = d;
            pick[k] = (e < a.experts) ? max(d, -104.0f) : -INFINITY;
        }
        float best_v = -INFINITY, best_p = -INFINITY;
        int best_e = a.experts;
        int best_k = -1;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            if (pick[k] > best_v) {
                best_v = pick[k];
                best_e = int(lane) + 32 * k;
                best_p = p[k];
                best_k = k;
            }
        }
        float mine = -INFINITY;
        int my_id = 0;
        for (int j = 0; j < a.used; ++j) {
            const float gmax = simd_max(best_v);
            const int gid = simd_min(best_v == gmax ? best_e : a.experts);
            int at = gid;
            float bp = -INFINITY;
            if (at >= a.experts) {
                at = j < a.experts ? j : 0;
                bp = -INFINITY;
            } else {
                bp = simd_broadcast(best_p, ushort(at & 31));
            }
            if (best_e == at && best_k >= 0) {
                pick[best_k] = -INFINITY;
                best_v = -INFINITY;
                best_p = -INFINITY;
                best_e = a.experts;
                best_k = -1;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best_v) {
                        best_v = pick[k];
                        best_e = int(lane) + 32 * k;
                        best_p = p[k];
                        best_k = k;
                    }
                }
            }
            if (int(lane) == j) { mine = bp; my_id = at; }
        }
        const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts;
        const float w = ok ? exp(mine) : 0.0f;
        const float sum_w = simd_sum(w);
        if (int(lane) < a.used) {
            if (my_id < 0 || my_id >= a.experts) {
                out_id = 0;
                out_w = 0.0f;
            } else {
                out_id = my_id;
                out_w = w / max(sum_w, 6.103515625e-5f);
                if (a.w_scale != 0.0f) out_w *= a.w_scale;
            }
        }
    } else {
        mx = simd_max(mx);
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] *= inv;
            pick[k] = e < a.experts ? p[k] : -INFINITY;
            if (e < a.experts && !(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                p[k] = 0.0f;
            }
        }
        float wsum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < a.used; ++j) {
            float best = -INFINITY, bp = 0.0f;
            int at = a.experts;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                if (pick[k] > best) {
                    best = pick[k];
                    at = int(lane) + 32 * k;
                    bp = p[k];
                }
            }
            for (int o = 16; o; o >>= 1) {
                const float b = simd_shuffle_xor(best, o);
                const int id = simd_shuffle_xor(at, o);
                const float wv = simd_shuffle_xor(bp, o);
                if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
            }
            if (at >= a.experts) {
                at = j < a.experts ? j : 0;
                bp = 0.0f;
            } else if (!isfinite(bp)) {
                bp = 0.0f;
            }
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
            }
            wsum += bp;
            if (int(lane) == j) { mine = bp; my_id = at; }
        }
        if (int(lane) < a.used) {
            if (my_id < 0 || my_id >= a.experts) {
                out_id = 0;
                out_w = 0.0f;
            } else {
                out_id = my_id;
                out_w = mine / max(wsum, 6.103515625e-5f);
                if (a.w_scale != 0.0f) out_w *= a.w_scale;
            }
        }
    }

    // All 32 lanes converge here for uniform simd_broadcast ascending-id rank.
    int rank = 0;
    for (int j = 0; j < a.used; ++j) {
        const int other = simd_broadcast(out_id, ushort(j));
        if (other < out_id) ++rank;
    }
    device MmvqIdsGroup* g = a.grp;
    if (int(lane) < a.used) {
        a.ids[lane] = out_id;
        a.weights[lane] = out_w;
        g->expert_id[rank] = out_id;
        g->start[rank] = rank;
        g->member[rank] = int(lane);
    }
    if (lane == 0u) {
        g->n_groups = a.used;
        g->start[a.used] = a.used;
        router_a10_write_chained_ind(a, a.used);
    }
}

template [[host_name("poly_a10_route_group_desc_v3_r8")]]
kernel decltype(poly_a10_route_group_desc_v3<2, 8>) poly_a10_route_group_desc_v3<2, 8>;
template [[host_name("poly_a10_route_group_desc_v3_r16")]]
kernel decltype(poly_a10_route_group_desc_v3<4, 16>) poly_a10_route_group_desc_v3<4, 16>;
template [[host_name("poly_a10_route_group_desc_v3_r32")]]
kernel decltype(poly_a10_route_group_desc_v3<8, 32>) poly_a10_route_group_desc_v3<8, 32>;
