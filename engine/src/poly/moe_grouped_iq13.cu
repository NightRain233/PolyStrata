// src/poly/moe_grouped_iq13.cu - Fused MoE grouped kernel shard
// (Group 3: IQ3_XXS=18, IQ3_S=21, IQ1_S=19, IQ1_M=29; +Q3_OPT on TY=18, 21).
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
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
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

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
template <int TY>
bool dispatch_gu_q3_one(int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                        const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                        size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                        const float* gate_scale, const float* up_scale,
                        float limit, int rr, int n_used, int n_embd, int n_ff) {
    if (nt == 256) {
        switch (max_cn) {
            case 1: launch_gu_ty<TY, 256, 1, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 4: launch_gu_ty<TY, 256, 4, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 8: launch_gu_ty<TY, 256, 8, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            default: return false;
        }
    }
    if (nt == 512) {
        switch (max_cn) {
            case 4: launch_gu_ty<TY, 512, 4, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            case 8: launch_gu_ty<TY, 512, 8, true>(grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff); return true;
            default: return false;
        }
    }
    return false;
}

template <int TY>
bool dispatch_down_q3_one(int nt, int max_cn, dim3 grid, size_t sh, cudaStream_t s,
                          const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                          size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                          int rr, int n_ff, int n_embd) {
    if (nt == 256) {
        switch (max_cn) {
            case 1: launch_down_ty<TY, 256, 1, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 4: launch_down_ty<TY, 256, 4, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 8: launch_down_ty<TY, 256, 8, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            default: return false;
        }
    }
    if (nt == 512) {
        switch (max_cn) {
            case 4: launch_down_ty<TY, 512, 4, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            case 8: launch_down_ty<TY, 512, 8, true>(grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd); return true;
            default: return false;
        }
    }
    return false;
}
#endif

}  // namespace

bool launch_gu_iq13(int gu_type, int nt, int max_cn, bool q3_opt, dim3 grid, size_t sh, cudaStream_t s,
                    const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                    size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                    const float* gate_scale, const float* up_scale,
                    float limit, int rr, int n_used, int n_embd, int n_ff) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (q3_opt) {
        if (gu_type == 18) return dispatch_gu_q3_one<18>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        if (gu_type == 21) return dispatch_gu_q3_one<21>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
    }
#else
    (void) q3_opt;
#endif
    switch (gu_type) {
        case 18: return dispatch_gu_one<18>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        case 19: return dispatch_gu_one<19>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        case 21: return dispatch_gu_one<21>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        case 29: return dispatch_gu_one<29>(nt, max_cn, grid, sh, s, table, ids, grp, up_off, gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);
        default: return false;
    }
}

bool launch_down_iq13(int d_type, int nt, int max_cn, bool q3_opt, dim3 grid, size_t sh, cudaStream_t s,
                      const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                      size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                      int rr, int n_ff, int n_embd) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (q3_opt) {
        if (d_type == 18) return dispatch_down_q3_one<18>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        if (d_type == 21) return dispatch_down_q3_one<21>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
    }
#else
    (void) q3_opt;
#endif
    switch (d_type) {
        case 18: return dispatch_down_one<18>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        case 19: return dispatch_down_one<19>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        case 21: return dispatch_down_one<21>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        case 29: return dispatch_down_one<29>(nt, max_cn, grid, sh, s, table, ids, grp, down_off, d_row, hq, out, rr, n_ff, n_embd);
        default: return false;
    }
}

}  // namespace strata::poly::moe_grouped_detail
