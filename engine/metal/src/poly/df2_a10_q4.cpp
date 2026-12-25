// metal/src/poly/df2_a10_q4.cpp - Opt-in Apple10 Metal 4 pipelined planar Q4_0 body GEMM
// (STRATA_METAL_DF2_Q4_MPP, default OFF) and contiguous TileQ4_0_N16 private draft LM head
// (STRATA_METAL_DF2_HEAD_Q4_N16, default OFF) in separate Metal 4 library "poly_dflash2_a10_q4".
#include "df2_a10_q4.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kDf2A10Q4LibName = "poly_dflash2_a10_q4";
constexpr size_t kTileQ4N16SbBytes = 1152u;  // 16 rows x 4 Q4_0 blocks (128 K elems): 1024B nibs + 128B half4 scales

std::atomic<int> g_override_df2_q4_mpp{-1};
std::atomic<int> g_override_df2_head_q4_n16{-1};
std::atomic<bool> g_df2_a10_q4_ever_compiled{false};

bool df2_q4_mpp_flag_on() noexcept {
    const int ov = g_override_df2_q4_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_Q4_MPP") == 1;
}

bool df2_head_q4_n16_flag_on() noexcept {
    const int ov = g_override_df2_head_q4_n16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q4_N16") == 1;
}

bool df2_a10_q4_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
           metal_detail::coop_k4();
}

struct Df2A10Q4Args {
    const void* x_h = nullptr;    // half[ncols, ni]
    const void* w_q[3]{};         // uchar[no[j], ni >> 1]
    const void* w_d[3]{};         // half[no[j], ni >> 5]
    void* y[3]{};                 // float[ncols, no[j]]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};       // prefix sum of ceil(no[j] / 16); tile_off[n_mats] == grid.x
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 1;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(Df2A10Q4Args) == 128, "Df2A10Q4Args size mismatch");

struct Df2A10Q4HeadArgs {
    const void* w_tile = nullptr;  // TileQ4_0_N16 [(pad_rows / 16) * (ni / 128) * 1152]
    const void* x_h = nullptr;     // half[ncols, ni]
    void* y = nullptr;             // float[ncols, pad_rows]
    int32_t ni = 0;
    int32_t pad_rows = 0;
    int32_t ncols = 0;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(Df2A10Q4HeadArgs) == 40, "Df2A10Q4HeadArgs size mismatch");

struct Df2HeadRepackQ4Args {
    const void* src = nullptr;      // raw target LM head [head_rows, ni]
    const void* row_idx = nullptr;  // optional int32[active_rows] (nullable -> identity)
    void* dst = nullptr;            // TileQ4_0_N16 [(pad_rows / 16) * (ni / 128) * 1152]
    uint64_t src_row_bytes = 0u;
    int32_t ni = 0;
    int32_t active_rows = 0;
    int32_t pad_rows = 0;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(Df2HeadRepackQ4Args) == 48, "Df2HeadRepackQ4Args size mismatch");

const char* kDf2A10Q4MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2A10Q4Args {
    device void* x_h;
    device void* w_q[3];
    device void* w_d[3];
    device void* y[3];
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    uint pad0;
};
static_assert(sizeof(Df2A10Q4Args) == 128, "Df2A10Q4Args size mismatch");

struct Df2A10Q4HeadArgs {
    device void* w_tile;
    device void* x_h;
    device void* y;
    int ni;
    int pad_rows;
    int ncols;
    uint pad0;
};
static_assert(sizeof(Df2A10Q4HeadArgs) == 40, "Df2A10Q4HeadArgs size mismatch");

struct Df2HeadRepackQ4Args {
    device const uchar* src;
    device const int* row_idx;
    device uchar* dst;
    ulong src_row_bytes;
    int ni;
    int active_rows;
    int pad_rows;
    uint pad0;
};
static_assert(sizeof(Df2HeadRepackQ4Args) == 48, "Df2HeadRepackQ4Args size mismatch");

// ============================================================================
// 1. Pipelined Apple10 Metal 4 Planar Q4_0 Body GEMM: matmul2d<16, 16, 32>
//    Reads existing planar Q4_0 layout (low nibbles = elems [0..15], high nibbles = [16..31],
//    zero-point = -8.0h, planar half scales) with 0 weight repack, 0 atomics, 0 global scratch.
// ============================================================================

template <int K_SG>
kernel void poly_df2_a10_q4_pipe_16(constant Df2A10Q4Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 2 || K_SG == 4 || K_SG == 8, "K_SG must be 2, 4, or 8");
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    threadgroup float red[K_SG][TM * TN];

    const int nb = a.ni >> 5;
    const int b_start = (int(sg) * nb) / K_SG;
    const int b_end = ((int(sg) + 1) * nb) / K_SG;

    device const uchar* w_q = static_cast<device const uchar*>(a.w_q[j]);
    device const half* w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h), dextents<int32_t, 2>(a.ni, a.ncols));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    const ulong nb_u = ulong(nb);
    const ulong row_qb = ulong(a.ni >> 1);
    bool ran_hoisted = false;

    if (half_cap == 8) {
        ran_hoisted = true;
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < cur_no);
        const bool v1 = (ncol1 < cur_no);

        if (b_start < b_end) {
            device const uchar* wq0 = (v0 ? (w_q + ulong(ncol0) * row_qb) : w_q) + ulong(b_start) * 16ul + ulong(l0);
            device const uchar* wq1 = (v1 ? (w_q + ulong(ncol1) * row_qb) : w_q) + ulong(b_start) * 16ul + ulong(l1);
            device const half* wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + ulong(b_start);
            device const half* wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + ulong(b_start);

            uint q0_cur = v0 ? *reinterpret_cast<device const uint*>(wq0) : 0u;
            uint q1_cur = v1 ? *reinterpret_cast<device const uint*>(wq1) : 0u;
            half d0_cur = v0 ? *wd0 : half(0.0h);
            half d1_cur = v1 ? *wd1 : half(0.0h);

            for (int b = b_start; b + 1 < b_end; ++b) {
                wq0 += 16ul;
                wq1 += 16ul;
                ++wd0;
                ++wd1;
                const uint q0_nxt = v0 ? *reinterpret_cast<device const uint*>(wq0) : 0u;
                const uint q1_nxt = v1 ? *reinterpret_cast<device const uint*>(wq1) : 0u;
                const half d0_nxt = v0 ? *wd0 : half(0.0h);
                const half d1_nxt = v1 ? *wd1 : half(0.0h);

                const half4 w0a = (half4(as_type<uchar4>(q0_cur & 0x0F0F0F0Fu)) - half4(8.0h)) * d0_cur;
                const half4 w0b = (half4(as_type<uchar4>((q0_cur >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d0_cur;
                const half4 w1a = (half4(as_type<uchar4>(q1_cur & 0x0F0F0F0Fu)) - half4(8.0h)) * d1_cur;
                const half4 w1b = (half4(as_type<uchar4>((q1_cur >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d1_cur;

                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;

                auto mA = tX.slice(b << 5, 0);
                op.run(mA, rw, acc);

                q0_cur = q0_nxt;
                q1_cur = q1_nxt;
                d0_cur = d0_nxt;
                d1_cur = d1_nxt;
            }
            {
                const half4 w0a = (half4(as_type<uchar4>(q0_cur & 0x0F0F0F0Fu)) - half4(8.0h)) * d0_cur;
                const half4 w0b = (half4(as_type<uchar4>((q0_cur >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d0_cur;
                const half4 w1a = (half4(as_type<uchar4>(q1_cur & 0x0F0F0F0Fu)) - half4(8.0h)) * d1_cur;
                const half4 w1b = (half4(as_type<uchar4>((q1_cur >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d1_cur;

                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;

                auto mA = tX.slice((b_end - 1) << 5, 0);
                op.run(mA, rw, acc);
            }
        }
    }
    if (!ran_hoisted) {
        for (int b = b_start; b < b_end; ++b) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                const int l = ix[0];
                half4 wa = half4(0.0h), wb = half4(0.0h);
                if (n_col < cur_no) {
                    const uint q = *reinterpret_cast<device const uint*>(
                        w_q + ulong(n_col) * row_qb + ulong(b) * 16ul + ulong(l));
                    const half d = w_d[ulong(n_col) * nb_u + ulong(b)];
                    wa = (half4(as_type<uchar4>(q & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
                    wb = (half4(as_type<uchar4>((q >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
                }
                rw[i] = wa.x; rw[i + 1] = wa.y; rw[i + 2] = wa.z; rw[i + 3] = wa.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = wb.x; rw[j2 + 1] = wb.y; rw[j2 + 2] = wb.z; rw[j2 + 3] = wb.w;
            }
            auto mA = tX.slice(b << 5, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = a.ncols * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < cur_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }
}

template [[host_name("poly_df2_a10_q4_pipe_16_k2")]]
kernel decltype(poly_df2_a10_q4_pipe_16<2>) poly_df2_a10_q4_pipe_16<2>;
template [[host_name("poly_df2_a10_q4_pipe_16_k4")]]
kernel decltype(poly_df2_a10_q4_pipe_16<4>) poly_df2_a10_q4_pipe_16<4>;
template [[host_name("poly_df2_a10_q4_pipe_16_k8")]]
kernel decltype(poly_df2_a10_q4_pipe_16<8>) poly_df2_a10_q4_pipe_16<8>;

// ============================================================================
// 2. Pipelined Apple10 Metal 4 Contiguous TileQ4_0_N16 Draft LM Head GEMM
//    Superblock = 16 rows x 4 Q4_0 blocks (128 K elems) = 1152 bytes:
//      [0..1023]:    uint4[16][4]  (row tr, word q in 0..3 -> {blk0[q], blk1[q], blk2[q], blk3[q]})
//      [1024..1151]: half4[16]     (row tr -> {d0, d1, d2, d3})
// ============================================================================

#define DF2_Q4_HEAD_STEP(Q0, Q1, D0, D1, KOFF)                                                           \
    do {                                                                                                 \
        const half4 w0a = (half4(as_type<uchar4>((Q0) & 0x0F0F0F0Fu)) - half4(8.0h)) * (D0);              \
        const half4 w0b = (half4(as_type<uchar4>(((Q0) >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * (D0);     \
        const half4 w1a = (half4(as_type<uchar4>((Q1) & 0x0F0F0F0Fu)) - half4(8.0h)) * (D1);              \
        const half4 w1b = (half4(as_type<uchar4>(((Q1) >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * (D1);     \
        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;                                      \
        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;                                    \
        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;                                      \
        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;                                  \
        auto mA = tX.slice((KOFF), 0);                                                                   \
        op.run(mA, rw, acc);                                                                             \
    } while (0)

template <int K_SG>
kernel void poly_df2_a10_q4_n16_head(constant Df2A10Q4HeadArgs& a [[buffer(0)]],
                                     uint tg_x [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 2 || K_SG == 4, "K_SG must be 2 or 4");
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int tile_r = int(tg_x);
    const int n0 = tile_r * TN;
    if (n0 >= a.pad_rows) return;

    threadgroup float red[K_SG][TM * TN];

    const int n_sb = a.ni >> 7;
    const int sb_start = (int(sg) * n_sb) / K_SG;
    const int sb_end = ((int(sg) + 1) * n_sb) / K_SG;

    device const uchar* tile_base =
        static_cast<device const uchar*>(a.w_tile) + ulong(tile_r) * ulong(n_sb) * 1152ul;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h), dextents<int32_t, 2>(a.ni, a.ncols));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;

    if (half_cap == 8) {
        ran_hoisted = true;
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int tr0 = ix0[1], q0 = ix0[0] >> 2;
        const int tr1 = ix1[1], q1 = ix1[0] >> 2;
        const ulong qoff0 = ulong(tr0) * 64ul + ulong(q0) * 16ul;
        const ulong qoff1 = ulong(tr1) * 64ul + ulong(q1) * 16ul;
        const ulong doff0 = 1024ul + ulong(tr0) * 8ul;
        const ulong doff1 = 1024ul + ulong(tr1) * 8ul;

        if (sb_start < sb_end) {
            device const uchar* sb_ptr = tile_base + ulong(sb_start) * 1152ul;
            uint4 qv0_cur = *reinterpret_cast<device const uint4*>(sb_ptr + qoff0);
            uint4 qv1_cur = *reinterpret_cast<device const uint4*>(sb_ptr + qoff1);
            half4 dv0_cur = *reinterpret_cast<device const half4*>(sb_ptr + doff0);
            half4 dv1_cur = *reinterpret_cast<device const half4*>(sb_ptr + doff1);

            for (int sb = sb_start; sb + 1 < sb_end; ++sb) {
                sb_ptr += 1152ul;
                const uint4 qv0_nxt = *reinterpret_cast<device const uint4*>(sb_ptr + qoff0);
                const uint4 qv1_nxt = *reinterpret_cast<device const uint4*>(sb_ptr + qoff1);
                const half4 dv0_nxt = *reinterpret_cast<device const half4*>(sb_ptr + doff0);
                const half4 dv1_nxt = *reinterpret_cast<device const half4*>(sb_ptr + doff1);

                const int k_base = sb << 7;
                DF2_Q4_HEAD_STEP(qv0_cur.x, qv1_cur.x, dv0_cur.x, dv1_cur.x, k_base);
                DF2_Q4_HEAD_STEP(qv0_cur.y, qv1_cur.y, dv0_cur.y, dv1_cur.y, k_base + 32);
                DF2_Q4_HEAD_STEP(qv0_cur.z, qv1_cur.z, dv0_cur.z, dv1_cur.z, k_base + 64);
                DF2_Q4_HEAD_STEP(qv0_cur.w, qv1_cur.w, dv0_cur.w, dv1_cur.w, k_base + 96);

                qv0_cur = qv0_nxt;
                qv1_cur = qv1_nxt;
                dv0_cur = dv0_nxt;
                dv1_cur = dv1_nxt;
            }
            {
                const int k_base = (sb_end - 1) << 7;
                DF2_Q4_HEAD_STEP(qv0_cur.x, qv1_cur.x, dv0_cur.x, dv1_cur.x, k_base);
                DF2_Q4_HEAD_STEP(qv0_cur.y, qv1_cur.y, dv0_cur.y, dv1_cur.y, k_base + 32);
                DF2_Q4_HEAD_STEP(qv0_cur.z, qv1_cur.z, dv0_cur.z, dv1_cur.z, k_base + 64);
                DF2_Q4_HEAD_STEP(qv0_cur.w, qv1_cur.w, dv0_cur.w, dv1_cur.w, k_base + 96);
            }
        }
    }
    if (!ran_hoisted) {
        for (int sb = sb_start; sb < sb_end; ++sb) {
            device const uchar* sb_ptr = tile_base + ulong(sb) * 1152ul;
#pragma clang loop unroll(full)
            for (int sub = 0; sub < 4; ++sub) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < half_cap; i += 4) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int tr = ix[1];
                    const int q = ix[0] >> 2;
                    const uint4 qv = *reinterpret_cast<device const uint4*>(
                        sb_ptr + ulong(tr) * 64ul + ulong(q) * 16ul);
                    const half4 dv = *reinterpret_cast<device const half4*>(
                        sb_ptr + 1024ul + ulong(tr) * 8ul);
                    const uint qw = (sub == 0) ? qv.x : ((sub == 1) ? qv.y : ((sub == 2) ? qv.z : qv.w));
                    const half dh = (sub == 0) ? dv.x : ((sub == 1) ? dv.y : ((sub == 2) ? dv.z : dv.w));
                    const half4 wa = (half4(as_type<uchar4>(qw & 0x0F0F0F0Fu)) - half4(8.0h)) * dh;
                    const half4 wb = (half4(as_type<uchar4>((qw >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * dh;
                    rw[i] = wa.x; rw[i + 1] = wa.y; rw[i + 2] = wa.z; rw[i + 3] = wa.w;
                    const uint16_t j2 = i + half_cap;
                    rw[j2] = wb.x; rw[j2 + 1] = wb.y; rw[j2 + 2] = wb.z; rw[j2 + 3] = wb.w;
                }
                auto mA = tX.slice((sb << 7) + (sub << 5), 0);
                op.run(mA, rw, acc);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y);
    const int tot_el = a.ncols * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        float sum = red[0][it];
#pragma clang loop unroll(full)
        for (int s = 1; s < K_SG; ++s) sum += red[s][it];
        out_base[ulong(r) * ulong(a.pad_rows) + ulong(n0 + f)] = sum;
    }
}

#undef DF2_Q4_HEAD_STEP

template [[host_name("poly_df2_a10_q4_n16_head_k2")]]
kernel decltype(poly_df2_a10_q4_n16_head<2>) poly_df2_a10_q4_n16_head<2>;
template [[host_name("poly_df2_a10_q4_n16_head_k4")]]
kernel decltype(poly_df2_a10_q4_n16_head<4>) poly_df2_a10_q4_n16_head<4>;

// ============================================================================
// 3. GPU Quantize + Repack Raw Target LM Head -> Contiguous TileQ4_0_N16
//    Grid: {pad_rows / 16, ni / 128, 1}, Threads: 64 (16 rows x 4 Q4_0 blocks).
//    FMT: 0 = F32, 1 = BF16, 2 = Q8_0, 3 = Q6_K.
// ============================================================================

template <int FMT>
kernel void poly_df2_head_repack_to_q4_n16(constant Df2HeadRepackQ4Args& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]]) {
    const int tile_r = int(tg.x);
    const int sb = int(tg.y);
    const int n_sb = a.ni >> 7;
    if (tile_r * 16 >= a.pad_rows || sb >= n_sb) return;

    const uint tr = uint(tid) >> 2u;   // 0..15
    const uint blk = uint(tid) & 3u;   // 0..3
    const int r = tile_r * 16 + int(tr);
    const int k0 = sb * 128 + int(blk) * 32;

    threadgroup uint s_q[16][4][4];
    threadgroup half s_d[16][4];

    uint packed[4] = {0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
    half d_h = half(0.0h);

    if (r < a.active_rows) {
        const int src_r = (a.row_idx != nullptr) ? a.row_idx[r] : r;
        device const uchar* src_row = a.src + ulong(src_r) * a.src_row_bytes;

        float v[32];
        if constexpr (FMT == 0) {
            device const float* p = reinterpret_cast<device const float*>(src_row) + ulong(k0);
            for (int i = 0; i < 32; ++i) v[i] = p[i];
        } else if constexpr (FMT == 1) {
            device const ushort* p = reinterpret_cast<device const ushort*>(src_row) + ulong(k0);
            for (int i = 0; i < 32; ++i) v[i] = as_type<float>(uint(p[i]) << 16u);
        } else if constexpr (FMT == 2) {
            device const uchar* bl = src_row + ulong(k0 >> 5) * 34ul;
            const float d = float(*reinterpret_cast<device const half*>(bl));
            device const char* qs = reinterpret_cast<device const char*>(bl + 2);
            for (int i = 0; i < 32; ++i) v[i] = d * float(qs[i]);
        } else {
            // Q6_K (FMT == 3): 256 elems / 210 bytes per superblock; k0 is a multiple of 32.
            const ulong q6_sb = ulong(k0 >> 8);
            device const uchar* bl = src_row + q6_sb * 210ul;
            const int n = (k0 >> 7) & 1;
            const int qd = int(blk);
            const float d = float(*reinterpret_cast<device const half*>(bl + 208));
            device const char* sc = reinterpret_cast<device const char*>(bl + 192 + 8 * n);
            const float ds0 = d * float(sc[2 * qd]);
            const float ds1 = d * float(sc[2 * qd + 1]);
            device const uchar* ql = bl + 64 * n + ((qd & 1) ? 32 : 0);
            device const uchar* qh = bl + 128 + 32 * n;
            const uint sl = (qd >> 1) ? 4u : 0u;
            const uint shh = uint(2 * qd);
            for (int l = 0; l < 16; ++l) {
                const uint q6 = ((uint(ql[l]) >> sl) & 0x0Fu) | (((uint(qh[l]) >> shh) & 0x03u) << 4u);
                v[l] = ds0 * float(int(q6) - 32);
            }
            for (int l = 16; l < 32; ++l) {
                const uint q6 = ((uint(ql[l]) >> sl) & 0x0Fu) | (((uint(qh[l]) >> shh) & 0x03u) << 4u);
                v[l] = ds1 * float(int(q6) - 32);
            }
        }

        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float av = fabs(v[i]);
            if (av > amax) amax = av;
        }
        const float d_f = min(amax / 7.0f, 65504.0f);
        d_h = half(d_f);
        const float d_eff = float(d_h);
        if (d_eff != 0.0f) {
            const float inv = 1.0f / d_eff;
            for (int q = 0; q < 4; ++q) {
                uint word = 0u;
                for (int b = 0; b < 4; ++b) {
                    const int i = q * 4 + b;
                    const uint q0 = uint(clamp(int(round(v[i] * inv)) + 8, 0, 15));
                    const uint q1 = uint(clamp(int(round(v[i + 16] * inv)) + 8, 0, 15));
                    word |= (q0 | (q1 << 4u)) << uint(b * 8);
                }
                packed[q] = word;
            }
        }
    }

    s_q[tr][0][blk] = packed[0];
    s_q[tr][1][blk] = packed[1];
    s_q[tr][2][blk] = packed[2];
    s_q[tr][3][blk] = packed[3];
    s_d[tr][blk] = d_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* dst_sb = a.dst + (ulong(tile_r) * ulong(n_sb) + ulong(sb)) * 1152ul;
    device uint4* dst_q4 = reinterpret_cast<device uint4*>(dst_sb);
    const uint out_tr = uint(tid) >> 2u;
    const uint out_q = uint(tid) & 3u;
    dst_q4[tid] = uint4(s_q[out_tr][out_q][0], s_q[out_tr][out_q][1],
                        s_q[out_tr][out_q][2], s_q[out_tr][out_q][3]);
    if (tid < 16u) {
        device half4* dst_d4 = reinterpret_cast<device half4*>(dst_sb + 1024ul);
        dst_d4[tid] = half4(s_d[tid][0], s_d[tid][1], s_d[tid][2], s_d[tid][3]);
    }
}

template [[host_name("poly_df2_head_repack_to_q4_n16_f32")]]
kernel decltype(poly_df2_head_repack_to_q4_n16<0>) poly_df2_head_repack_to_q4_n16<0>;
template [[host_name("poly_df2_head_repack_to_q4_n16_bf16")]]
kernel decltype(poly_df2_head_repack_to_q4_n16<1>) poly_df2_head_repack_to_q4_n16<1>;
template [[host_name("poly_df2_head_repack_to_q4_n16_q8_0")]]
kernel decltype(poly_df2_head_repack_to_q4_n16<2>) poly_df2_head_repack_to_q4_n16<2>;
template [[host_name("poly_df2_head_repack_to_q4_n16_q6k")]]
kernel decltype(poly_df2_head_repack_to_q4_n16<3>) poly_df2_head_repack_to_q4_n16<3>;
)MSL";

const std::string& df2_a10_q4_source_impl() {
    static const std::string src(kDf2A10Q4MslSource);
    return src;
}

bool df2_a10_q4_pipe_ok(const char* name, uint32_t need_threads) noexcept {
    try {
        g_df2_a10_q4_ever_compiled.store(true, std::memory_order_relaxed);
        std::string err;
        auto* p = metal_detail::pipeline(kDf2A10Q4LibName, df2_a10_q4_source_impl().c_str(),
                                         name, err, /*fast_math=*/true);
        return p != nullptr && gpu::metal::max_threads(p) >= need_threads;
    } catch (...) {
        return false;
    }
}

bool df2_a10_q4_body_pipelines_ready() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    static const bool ok =
        df2_a10_q4_pipe_ok("poly_df2_a10_q4_pipe_16_k2", 64u) &&
        df2_a10_q4_pipe_ok("poly_df2_a10_q4_pipe_16_k4", 128u) &&
        df2_a10_q4_pipe_ok("poly_df2_a10_q4_pipe_16_k8", 256u);
    return ok;
}

bool df2_a10_q4_head_pipelines_ready() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    static const bool ok =
        df2_a10_q4_pipe_ok("poly_df2_a10_q4_n16_head_k2", 64u) &&
        df2_a10_q4_pipe_ok("poly_df2_a10_q4_n16_head_k4", 128u) &&
        df2_a10_q4_pipe_ok("poly_df2_head_repack_to_q4_n16_q6k", 64u) &&
        df2_a10_q4_pipe_ok("poly_df2_head_repack_to_q4_n16_q8_0", 64u) &&
        df2_a10_q4_pipe_ok("poly_df2_head_repack_to_q4_n16_bf16", 64u) &&
        df2_a10_q4_pipe_ok("poly_df2_head_repack_to_q4_n16_f32", 64u);
    return ok;
}

const char* repack_kernel_for_type(uint32_t head_type, int n_in, size_t& src_row_bytes_out) noexcept {
    switch (head_type) {
    case 0u:
        src_row_bytes_out = size_t(n_in) * 4u;
        return "poly_df2_head_repack_to_q4_n16_f32";
    case 30u:
        src_row_bytes_out = size_t(n_in) * 2u;
        return "poly_df2_head_repack_to_q4_n16_bf16";
    case 8u:
        src_row_bytes_out = size_t(quant::row_bytes(8, n_in));
        return (src_row_bytes_out > 0u) ? "poly_df2_head_repack_to_q4_n16_q8_0" : nullptr;
    case 14u:
        if ((n_in % 256) != 0) return nullptr;
        src_row_bytes_out = size_t(quant::row_bytes(14, n_in));
        return (src_row_bytes_out > 0u) ? "poly_df2_head_repack_to_q4_n16_q6k" : nullptr;
    default:
        return nullptr;
    }
}

bool dispatch_repack_impl(uint32_t head_type, const void* src, const int32_t* row_idx,
                          void* dst, int n_in, int64_t active_rows, int64_t pad_rows,
                          void* stream) {
    if (!src || !dst || n_in < 128 || (n_in & 127) != 0) return false;
    if (active_rows < 1 || pad_rows < active_rows || (pad_rows & 15LL) != 0) return false;
    if (pad_rows > int64_t(std::numeric_limits<int32_t>::max())) return false;

    int64_t expected_pad = 0;
    size_t dst_bytes = 0;
    if (!metal_df2_head_q4_n16_layout(n_in, active_rows, expected_pad, dst_bytes) ||
        pad_rows != expected_pad) {
        return false;
    }

    size_t src_row_bytes = 0;
    const char* kname = repack_kernel_for_type(head_type, n_in, src_row_bytes);
    if (!kname || src_row_bytes == 0u) return false;

    Df2HeadRepackQ4Args a{};
    a.src = src;
    a.row_idx = row_idx;
    a.dst = dst;
    a.src_row_bytes = uint64_t(src_row_bytes);
    a.ni = n_in;
    a.active_rows = int32_t(active_rows);
    a.pad_rows = int32_t(pad_rows);

    const void* ptrs[3]{};
    gpu::metal::Access modes[3]{};
    size_t sizes[3]{};
    size_t nres = 0;
    ptrs[nres] = src;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = 0u;
    if (row_idx) {
        ptrs[nres] = row_idx;
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = size_t(active_rows) * sizeof(int32_t);
    }
    ptrs[nres] = dst;
    modes[nres] = gpu::metal::Access::W;
    sizes[nres++] = dst_bytes;

    g_df2_a10_q4_ever_compiled.store(true, std::memory_order_relaxed);
    metal_detail::dispatch(kDf2A10Q4LibName, df2_a10_q4_source_impl(), kname, a, stream,
                           {uint32_t(pad_rows / 16LL), uint32_t(n_in / 128), 1u}, 64u,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

}  // namespace

void metal_df2_q4_mpp_set_override(int mode) noexcept {
    g_override_df2_q4_mpp.store(mode, std::memory_order_relaxed);
}

bool metal_df2_q4_mpp_enabled() noexcept {
    if (!df2_q4_mpp_flag_on()) return false;
    return df2_a10_q4_hw_capable() && df2_a10_q4_body_pipelines_ready();
}

int metal_df2_q4_mpp_pick_ksg(int n_in) noexcept {
    if (n_in < 64 || (n_in & 31) != 0) return 0;
    const int nb = n_in >> 5;
    if (nb >= 8) return 8;
    if (nb >= 4) return 4;
    if (nb >= 2) return 2;
    return 0;
}

bool metal_df2_a10_q4_gemm(const void* const* w_q, const void* const* w_d, const void* x_h,
                           float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                           void* stream, int k_sg_override) {
    if (!df2_a10_q4_hw_capable()) return false;
    if (!w_q || !w_d || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 1 || ncols > 16 || n_in < 64 || (n_in & 31) != 0) {
        return false;
    }

    const int nb = n_in >> 5;
    const int k_sg = (k_sg_override > 0) ? k_sg_override : metal_df2_q4_mpp_pick_ksg(n_in);
    const char* kname = nullptr;
    if (k_sg == 2 && nb >= 2) kname = "poly_df2_a10_q4_pipe_16_k2";
    else if (k_sg == 4 && nb >= 4) kname = "poly_df2_a10_q4_pipe_16_k4";
    else if (k_sg == 8 && nb >= 8) kname = "poly_df2_a10_q4_pipe_16_k8";
    else return false;

    if (!df2_a10_q4_body_pipelines_ready()) return false;

    Df2A10Q4Args a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.tile_off[0] = 0u;

    const void* ptrs[10]{};
    gpu::metal::Access modes[10]{};
    size_t sizes[10]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * sizeof(uint16_t);

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + 15) / 16);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in >> 1);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * sizeof(uint16_t);
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                    2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in)});
    }

    metal_detail::dispatch(kDf2A10Q4LibName, df2_a10_q4_source_impl(), kname, a, stream,
                           {total_tiles, 1u, 1u}, uint32_t(k_sg * 32),
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

void metal_df2_head_q4_n16_set_override(int mode) noexcept {
    g_override_df2_head_q4_n16.store(mode, std::memory_order_relaxed);
}

bool metal_df2_head_q4_n16_enabled() noexcept {
    if (!df2_head_q4_n16_flag_on()) return false;
    return df2_a10_q4_hw_capable() && df2_a10_q4_head_pipelines_ready();
}

int metal_df2_head_q4_n16_pick_ksg(int n_in, int64_t pad_rows) noexcept {
    if (n_in < 128 || (n_in & 127) != 0 || pad_rows < 16 || (pad_rows & 15LL) != 0) return 0;
    const int n_sb = n_in >> 7;
    if (pad_rows <= 65536LL && n_sb >= 4) return 4;
    return 2;
}

bool metal_df2_head_q4_n16_layout(int n_in, int64_t active_rows,
                                  int64_t& pad_rows_out, size_t& bytes_out) noexcept {
    pad_rows_out = 0;
    bytes_out = 0;
    if (n_in < 128 || (n_in & 127) != 0 || active_rows < 1) return false;
    if (active_rows > std::numeric_limits<int64_t>::max() - 15LL) return false;
    const int64_t pad_rows = ((active_rows + 15LL) / 16LL) * 16LL;
    if (pad_rows > int64_t(std::numeric_limits<int32_t>::max())) return false;

    const size_t n_tiles = size_t(pad_rows / 16LL);
    const size_t n_sb = size_t(n_in >> 7);
    if (n_sb > std::numeric_limits<size_t>::max() / kTileQ4N16SbBytes) return false;
    const size_t tile_bytes = n_sb * kTileQ4N16SbBytes;
    if (n_tiles > std::numeric_limits<size_t>::max() / tile_bytes) return false;

    pad_rows_out = pad_rows;
    bytes_out = n_tiles * tile_bytes;
    return true;
}

bool metal_df2_head_repack_to_q4_n16(uint32_t head_type, const void* src, const int32_t* row_idx,
                                     void* dst, int n_in, int64_t active_rows, int64_t pad_rows,
                                     void* stream) {
    if (!df2_a10_q4_hw_capable() || !df2_a10_q4_head_pipelines_ready()) return false;
    return dispatch_repack_impl(head_type, src, row_idx, dst, n_in, active_rows, pad_rows, stream);
}

bool metal_df2_head_repack_to_q4_n16_test_raw(uint32_t head_type, const void* src, const int32_t* row_idx,
                                              void* dst, int n_in, int64_t active_rows, int64_t pad_rows,
                                              void* stream) {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    if (!df2_a10_q4_head_pipelines_ready()) return false;
    return dispatch_repack_impl(head_type, src, row_idx, dst, n_in, active_rows, pad_rows, stream);
}

bool metal_df2_a10_q4_n16_head(const void* w_tile, const void* x_h, float* y,
                               int n_in, int64_t pad_rows, int ncols, void* stream,
                               int k_sg_override) {
    if (!df2_a10_q4_hw_capable()) return false;
    if (!w_tile || !x_h || !y) return false;
    if (n_in < 128 || (n_in & 127) != 0 || pad_rows < 16 || (pad_rows & 15LL) != 0) return false;
    if (pad_rows > int64_t(std::numeric_limits<int32_t>::max())) return false;
    if (ncols < 1 || ncols > 16) return false;

    const int n_sb = n_in >> 7;
    const int k_sg = (k_sg_override > 0) ? k_sg_override : metal_df2_head_q4_n16_pick_ksg(n_in, pad_rows);
    const char* kname = nullptr;
    if (k_sg == 2) kname = "poly_df2_a10_q4_n16_head_k2";
    else if (k_sg == 4 && n_sb >= 4) kname = "poly_df2_a10_q4_n16_head_k4";
    else return false;

    if (!df2_a10_q4_head_pipelines_ready()) return false;

    int64_t expected_pad = 0;
    size_t w_bytes = 0;
    if (!metal_df2_head_q4_n16_layout(n_in, pad_rows, expected_pad, w_bytes) ||
        expected_pad != pad_rows) {
        return false;
    }

    Df2A10Q4HeadArgs a{};
    a.w_tile = w_tile;
    a.x_h = x_h;
    a.y = y;
    a.ni = n_in;
    a.pad_rows = int32_t(pad_rows);
    a.ncols = ncols;

    const void* ptrs[3] = {w_tile, x_h, y};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {
        w_bytes,
        size_t(ncols) * size_t(n_in) * sizeof(uint16_t),
        size_t(ncols) * size_t(pad_rows) * sizeof(float)};

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, uint64_t(w_bytes),
                                    2ULL * uint64_t(ncols) * uint64_t(pad_rows) * uint64_t(n_in)});
    }

    metal_detail::dispatch(kDf2A10Q4LibName, df2_a10_q4_source_impl(), kname, a, stream,
                           {uint32_t(pad_rows / 16LL), 1u, 1u}, uint32_t(k_sg * 32),
                           {ptrs, 3u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

const char* metal_df2_a10_q4_lib_name() noexcept {
    return kDf2A10Q4LibName;
}

const std::string& metal_df2_a10_q4_source() {
    return df2_a10_q4_source_impl();
}

bool metal_df2_a10_q4_ever_compiled() noexcept {
    return g_df2_a10_q4_ever_compiled.load(std::memory_order_relaxed);
}

bool metal_df2_a10_q4_compile_all_pipelines() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    return df2_a10_q4_body_pipelines_ready() && df2_a10_q4_head_pipelines_ready();
}

}  // namespace strata::poly
