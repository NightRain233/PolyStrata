// src/poly/moe_grouped_kquant.cu - Fused MoE grouped kernel shard (Group 1: Q4_K=12, Q5_K=13, Q6_K=14).
#include "moe_grouped_kernels.cuh"

namespace strata::poly::moe_grouped_detail {

namespace {

template <int TY>
bool dispatch_gu_one(int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                     const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                     size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                     const float* gate_scale, const float* up_scale,
                     float limit, int rr, int n_used, int n_embd, int n_ff) {
    if (nt == 256) {
        switch (max_cn) {
            case 1: launch_gu_ty<TY, 256, 1>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 2: launch_gu_ty<TY, 256, 2>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 4: launch_gu_ty<TY, 256, 4>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 8: launch_gu_ty<TY, 256, 8>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            default: return false;
        }
    }
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (nt == 512) {
        switch (max_cn) {
            case 4: launch_gu_ty<TY, 512, 4>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 8: launch_gu_ty<TY, 512, 8>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            default: return false;
        }
    }
#elif defined(__HIPCC__)
    if constexpr (TY == 12 || TY == 13) {
        if (nt == 512 && max_cn == 4) {
            launch_gu_ty<TY, 512, 4, false, false>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return true;
        }
    }
#endif
    return false;
}

template <int TY>
bool dispatch_down_one(int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                       const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                       size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                       int rr, int n_ff, int n_embd) {
    if (nt == 256) {
        switch (max_cn) {
            case 1: launch_down_ty<TY, 256, 1>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 2: launch_down_ty<TY, 256, 2>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 4: launch_down_ty<TY, 256, 4>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 8: launch_down_ty<TY, 256, 8>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            default: return false;
        }
    }
#if !defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (nt == 512) {
        switch (max_cn) {
            case 4: launch_down_ty<TY, 512, 4>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 8: launch_down_ty<TY, 512, 8>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            default: return false;
        }
    }
#endif
    return false;
}

}  // namespace

bool launch_gu_kquant(int gu_type, int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                      const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                      size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                      const float* gate_scale, const float* up_scale,
                      float limit, int rr, int n_used, int n_embd, int n_ff) {
    switch (gu_type) {
        case 12: return dispatch_gu_one<12>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        case 13: return dispatch_gu_one<13>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        case 14: return dispatch_gu_one<14>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        default: return false;
    }
}

#if defined(__HIPCC__)
bool launch_gu_kquant_kstage(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                             const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                             size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                             const float* gate_scale, const float* up_scale,
                             float limit, int rr, int n_used, int n_embd, int n_ff) {
    switch (gu_type) {
        case 12:
            launch_gu_ty<12, 512, kLdsNt, false, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                                       gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return true;
        case 13:
            launch_gu_ty<13, 512, kLdsNt, false, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                                       gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return true;
        case 14:
            launch_gu_ty<14, 256, kLdsNt, false, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq,
                                                       gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
            return true;
        default:
            return false;
    }
}
#endif

bool launch_down_kquant(int d_type, int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                        const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                        size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                        int rr, int n_ff, int n_embd) {
    switch (d_type) {
        case 12: return dispatch_down_one<12>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        case 13: return dispatch_down_one<13>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        case 14: return dispatch_down_one<14>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        default: return false;
    }
}

}  // namespace strata::poly::moe_grouped_detail
