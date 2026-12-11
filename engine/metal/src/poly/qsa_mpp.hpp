// metal/src/poly/qsa_mpp.hpp - Apple10 Metal 4 MPP COOP_K4 QSA batch attention dispatcher.
#pragma once

#include "strata/poly/kernels.hpp"
#include <cstdint>

namespace strata::poly::metal_detail {

/// Dispatches Metal 4 MPP COOP_K4 QSA batch attention when STRATA_METAL_QSA_MPP=1, coop_k4()==true,
/// dim==256, 1<=G<=16, and gpu::metal::optimize()==true. Returns false to fall back cleanly.
bool qsa_mpp_attend_batch(const float* q, const uint16_t* keys, const uint16_t* vals,
                          Kvq8 kq8, Kvq8 vq8, const int32_t* sel_ids, int sel_cap,
                          const int32_t* sel_count, float* out, int dim, int n_head,
                          int n_kv, int rows, float scale, int ring, void* stream);

}  // namespace strata::poly::metal_detail
