// src/poly/dflash2_poly_nvfp4.cuh - Internal CUDA/HIP seam between dflash2_poly.cu and dflash2_poly_nvfp4.cu.
//
// Isolates heavy B<=16 pipelined INT8 TC GEMM instantiations (gemm_b16_tc_v1_kernel) and native ModelOpt
// NVFP4 weight loading / cuBLASLt linear + LM head dispatch in a separate translation unit so
// dflash2_poly.cu stays free of muse_nvfp4_dense.hpp and keeps its .cu.o .text comfortably below 8 MiB.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly::muse_nvfp4_dense {
struct Nvfp4Matrix;
}  // namespace strata::poly::muse_nvfp4_dense

namespace strata::poly::df2_nvfp4_detail {

struct Df2B16Seg {
    const void* q = nullptr;
    const void* d = nullptr;  // device const __half*
    float* y = nullptr;
    int n_out = 0;
    int row0 = 0;
};

struct Df2B16Segs {
    Df2B16Seg s[3];
    int n = 0;
    int total_rows = 0;
};

/// Dispatches sm_80+ pipelined B<=16 INT8 Tensor Core GEMM (Q4_0 or Q8_0) when df2_b16_fast_enabled()
/// and all alignment/shape preconditions hold. Returns false cleanly if not dispatched.
bool launch_df2_gemm_b16_tc(bool is_q4, bool sm80, const Df2B16Segs& segs, const int8_t* xq,
                            const float* xd, int n_in, int ncols, void* stream,
                            const char*& kernel_tag_out);

/// Opaque NVFP4 drafter weight + cuBLASLt linear/head context (defined in dflash2_poly_nvfp4.cu).
struct Df2Nvfp4State;

using Nv4LookupFn = std::function<bool(const std::string& name, std::string& dtype_out, int64_t& elems_out)>;
using Nv4ReadFn = std::function<bool(const std::string& name, std::vector<uint8_t>& out, std::string& err)>;

bool nv4_device_supported(int device) noexcept;
bool nv4_head_f32_enabled() noexcept;

Df2Nvfp4State* nv4_create();
void nv4_destroy(Df2Nvfp4State* s) noexcept;
void nv4_clear_head(Df2Nvfp4State* s) noexcept;

bool nv4_has_ctx(const Df2Nvfp4State* s) noexcept;
bool nv4_sm120_plan_active(const Df2Nvfp4State* s) noexcept;
bool nv4_sm121_pad16_active(const Df2Nvfp4State* s) noexcept;
bool nv4_has_head(const Df2Nvfp4State* s) noexcept;
bool nv4_all_gate_up_fused(const Df2Nvfp4State* s) noexcept;
bool nv4_layer_has_gate_up(const Df2Nvfp4State* s, int l) noexcept;

bool nv4_load_safetensors(Df2Nvfp4State* s, int device, int num_layers, int N, int I, int HQ, int KV, int TAP_N,
                          const Nv4LookupFn& lookup, const Nv4ReadFn& read_fn,
                          size_t& arena_bytes_out, std::string& err);

bool nv4_bind_head(Df2Nvfp4State* s, int device, int hidden_size, int top_blocks, int top_chunk_max,
                   const muse_nvfp4_dense::Nvfp4Matrix& head, void* stream,
                   const void*& head_w_out, int64_t& n_dvocab_out, float& head_scale_out, std::string& err);

bool nv4_prewarm_solo(Df2Nvfp4State* s, bool wq_nv4, int N, int I, int HQ, int TAP_N, int DYN_R, int R, int B,
                      void* stream, bool& scratch_resized_out, std::string& err);

bool nv4_prewarm_batch(Df2Nvfp4State* s, bool wq_nv4, int N, int I, int HQ, int TAP_N, int DYN_R, int R,
                       int B_all, int M_head, int total_ctx, void* stream,
                       bool& scratch_resized_out, std::string& err);

bool nv4_bf16_matmul_f32(Df2Nvfp4State* s, const void* w_bf16, const float* x, float* y,
                         int m, int n_out, int n_in, void* stream, int nv_slot);

void nv4_matmul_fc(Df2Nvfp4State* s, const float* x, float* y, int m, void* stream, int nv_slot);
void nv4_matmul_kv(Df2Nvfp4State* s, int l, const float* h_in, float* kv_tmp, float* kc, float* vc,
                   int m, int KV, void* stream, int nv_slot);
void nv4_matmul_qkv(Df2Nvfp4State* s, int l, const float* xc, float* qkv_tmp, float* q, float* k, float* v,
                    int m, int HQ, int KV, void* stream, int nv_slot);
void nv4_matmul_o(Df2Nvfp4State* s, int l, const float* ao, float* o, int m, void* stream, int nv_slot);
void nv4_matmul_gate_up_down(Df2Nvfp4State* s, int l, const float* xc, float* gate_buf, float* swi_buf,
                             float* mlp_out, int m, int I, void* stream, int nv_slot);
void nv4_matmul_gate_up_sep(Df2Nvfp4State* s, int l, const float* xc, float* gate_buf, float* up_buf,
                            int m, void* stream, int nv_slot);
void nv4_matmul_down(Df2Nvfp4State* s, int l, const float* swi_buf, float* mlp_out,
                     int m, void* stream, int nv_slot);
void nv4_matmul_head(Df2Nvfp4State* s, const float* x, float* logits, int m, void* stream,
                     int nv_slot, bool head_f32);

}  // namespace strata::poly::df2_nvfp4_detail
