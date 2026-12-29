// metal/src/poly/gdn_a10_nax.metal - Apple10 Metal 4 FP32 NAX matmul2d<16, 16, 32> Stage-2
// Adjoint Query Back-Propagation GDN decode (opt-in STRATA_METAL_GDN_A10_NAX_F32=1, default OFF).
//   - Compiled lazily into its own library "poly_gdn_a10_nax" ONLY when enabled (0 compile cost when OFF).
//   - Reuses exact GdnA10Args (152 B) and exact Stage-1 poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm.
//   - Grid: {v_heads * 4, 1, 1} (P=4), Threads: 128 (4 SGs), ~9.1 KiB aliased TGSM (s_z -> s_out[4][256]).
//   - FP32 state ONLY; handles both linear (d_tree == nullptr) and arbitrary tree (d_tree != nullptr).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct alignas(16) GdnA10PolyTreeSpec16 {
    uchar  n;
    uchar  is_linear;
    uchar  max_branch_slot;
    uchar  _pad[5];
    char   parent[16];
    uchar  depth[16];
    char   branch_slot[16];
    ushort mask[16];
    uchar  anc[16][16];
    char   gdn_anc[16][3];
    char   ple_anc[16][3];
    uchar  _tail_pad[8];
};
static_assert(sizeof(GdnA10PolyTreeSpec16) == 448, "GdnA10PolyTreeSpec16 size mismatch");

struct GdnA10Args {
    device const float* qkv_gate;             // [rows, conv_dim + d_inner]
    device const float* beta_alpha;           // [rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4]
    device const float* past;                 // [conv_dim, 3] (read-only)
    device float* ro_raw_qkv;                 // [rows, conv_dim]
    device float* ro_qkv;                     // [rows, conv_dim]
    device float* ro_alpha;                   // [rows, v_heads]
    device float* ro_beta;                    // [rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device float* state;                      // [v_heads, 128, 128] FP32 (read-only)
    device const float* o_norm;               // [128]
    coherent(device) device float* gated_io;  // [rows, d_inner] (coherent intermediate)
    device half* out_xh;                      // [rows, d_inner] (FP16 output for B.wo)
    device atomic_uint* head_done;            // [>= v_heads * head_done_stride] zero-initialized per-head counter
    device const GdnA10PolyTreeSpec16* d_tree;// optional Tree16 spec (nullptr => linear chain)
    int v_heads;
    int k_heads;
    int rows;
    int conv_dim;
    float eps;
    uint head_done_stride;
};
static_assert(sizeof(GdnA10Args) == 152, "GdnA10Args size mismatch");

union GdnA10NaxBuf {
    float f[16 * 128];
    float4 f4[16 * 32];
};
static_assert(sizeof(GdnA10NaxBuf) == 8192, "GdnA10NaxBuf must be 8 KiB");

// Vectorized zero-loop-barrier coherent epilogue specialized for P=4, N_SG=4 (128 threads):
// 1 SG = 1 row (32 lanes x float4 = 128 dims), coherent float4 gated_io read -> half4 out_xh write.
// Caller guarantees 16B alignment on qkv_gate, o_norm, gated_io, and out_xh (all row strides >= 256B).
inline void gdn_a10_epilogue_half_vec4_p4(constant GdnA10Args& a, int h, int rows, int n_valid,
                                          uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int P = 4;
    constexpr int N_SG = 4;
    const uint hd_slot = uint(h) * a.head_done_stride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const ulong d_inner = ulong(a.v_heads) * 128ul;
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
    const float eps = a.eps;
    const float4 ow4 = reinterpret_cast<device const float4*>(a.o_norm)[lane];

    for (int t = int(sg); t < rows; t += N_SG) {
        const ulong out_base = ulong(t) * d_inner + ulong(h) * 128ul + ulong(lane) * 4ul;
        if (t >= n_valid) {
            *reinterpret_cast<device half4*>(a.out_xh + out_base) = half4(0.0f);
            continue;
        }
        const float4 o4 = *reinterpret_cast<coherent(device) device const float4*>(a.gated_io + out_base);
        const float os = simd_sum(dot(o4, o4));
        const float inv_rms = rsqrt(os / 128.0f + eps);
        const float4 z4 = *reinterpret_cast<device const float4*>(
            a.qkv_gate + ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(lane) * 4ul);
        const float4 sig4 = 1.0f / (1.0f + exp(-z4));
        const float4 y4 = o4 * inv_rms * ow4 * sig4;
        *reinterpret_cast<device half4*>(a.out_xh + out_base) =
            half4(clamp(y4, float4(-65504.0f), float4(65504.0f)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

// Stage 2 (FP32 NAX matmul2d<16, 16, 32> Adjoint Query Back-Propagation):
//   - P=4 (128 TGs @ v_heads=32, 32 cols/TG), Threads: 128 (4 SGs: 2 N-halves x 2 K-halves).
//   - ~9.1 KiB aliased TGSM: s_buf holds s_z[16][128] during matmul2d, then aliases s_out[4][256] after barrier.
//   - Cycle-guarded parent walk, full r in [0, n_valid) y_path accumulation for arbitrary tree parent indices,
//     zero-fill of gated_io/out_xh for [n_valid, rows), zero state/past mutation.
// Grid: {v_heads * 4, 1, 1}, Threads: 128.
kernel void poly_a10_gdn_adjoint_s2_nax_p4(constant GdnA10Args& a [[buffer(0)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int P = 4;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 16;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const int h = int(tg) / P;
    if (h >= v_heads || rows <= 0 || rows > MAX_M) return;

    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    alignas(16) threadgroup GdnA10NaxBuf s_buf;
    threadgroup float s_c[MAX_M * MAX_M];
    threadgroup float s_dc[MAX_M];
    threadgroup float s_sh[MAX_M];
    threadgroup char s_par[MAX_M];
    threadgroup uint s_is_last;

    device const GdnA10PolyTreeSpec16* d_tree = a.d_tree;
    const int n_valid = (d_tree != nullptr) ? min(rows, int(d_tree->n)) : rows;

    if (tid < uint(n_valid)) {
        const int idx = int(tid);
        s_dc[idx] = a.ro_alpha[ulong(idx) * ulong(v_heads) + ulong(h)];
        s_sh[idx] = a.ro_beta[ulong(idx) * ulong(v_heads) + ulong(h)];
        s_par[idx] = (d_tree != nullptr) ? d_tree->parent[idx] : char(idx - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: adjoint query back-propagation reading k4 directly from L1-cached ro_qkv.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = reinterpret_cast<device const float4*>(
            a.ro_qkv + ulong(m) * row_n + ulong(hk) * 128ul)[lane];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = reinterpret_cast<device const float4*>(
                a.ro_qkv + ulong(cur) * row_n + keys + ulong(hk) * 128ul)[lane];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_buf.f4[m * 32 + int(lane)] = u4;
    }
    for (int m = n_valid + int(sg); m < MAX_M; m += N_SG) {
        s_buf.f4[m * 32 + int(lane)] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: FP32 NAX matmul2d<16, 16, 32> computing S_0[h, j0..j0+15, k0..k0+63] * Z[0..15, k0..k0+63]^T.
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tZ(
        s_buf.f, dextents<int32_t, 2>(DIM, MAX_M));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tS(
        a.state + ulong(h) * 128ul * 128ul, dextents<int32_t, 2>(DIM, 128));
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const int n_half = int(sg >> 1u);
    const int k_half = int(sg & 1u);
    const int j0 = p * 32 + n_half * 16;
    const int k0 = k_half * 64;

    auto mA0 = tZ.slice(0, 0);
    auto mB0 = tS.slice(0, j0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    {
        auto mA = tZ.slice(k0, 0);
        auto mB = tS.slice(k0, j0);
        op.run(mA, mB, acc);
    }
    {
        auto mA = tZ.slice(k0 + 32, 0);
        auto mB = tS.slice(k0 + 32, j0);
        op.run(mA, mB, acc);
    }

    // All 4 SGs must finish reading s_buf (s_z) before aliasing it to s_out[4][256] + s_v[16][32].
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // First 4 KiB: s_out[4][256] (1024 floats); upper 2 KiB (s_buf.f + 1024): s_v[16][32] (512 floats).
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(
        s_buf.f + int(sg) * 256, dextents<int32_t, 2>(16, 16));
    acc.store(tO);
    threadgroup float* s_v = s_buf.f + 1024;
    const ulong col_off = ulong(h) * 128ul + ulong(p * 32 + int(lane));
    for (int r = int(sg); r < n_valid; r += N_SG) {
        s_v[r * 32 + int(lane)] = a.ro_qkv[ulong(r) * row_n + 2ul * keys + col_off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 128 threads active (4 SGs x 32 coalesced lanes = 128B cache-line coherent stores):
    // combine K-halves, add full [0, n_valid) tree-safe y_path, and zero-fill [n_valid, rows).
    const int half_col = int(lane >> 4u);
    const int sub_lane = int(lane & 15u);
    const int o_base0 = (half_col * 2) * 256 + sub_lane;
    const int o_base1 = (half_col * 2 + 1) * 256 + sub_lane;
    for (int m = int(sg); m < n_valid; m += N_SG) {
        float y = s_buf.f[o_base0 + m * 16] + s_buf.f[o_base1 + m * 16];
        for (int r = 0; r < n_valid; ++r) {
            y = fma(s_c[m * MAX_M + r], s_v[r * 32 + int(lane)], y);
        }
        a.gated_io[ulong(m) * d_inner + col_off] = y;
    }
    for (int mz = n_valid + int(sg); mz < rows; mz += N_SG) {
        a.gated_io[ulong(mz) * d_inner + col_off] = 0.0f;
    }

    gdn_a10_epilogue_half_vec4_p4(a, h, rows, n_valid, tid, sg, lane, s_is_last);
}
