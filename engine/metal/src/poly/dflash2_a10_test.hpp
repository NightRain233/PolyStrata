// metal/src/poly/dflash2_a10_test.hpp - Internal test & benchmark hooks for DFlash2 Turbo Suite on Metal.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {
struct PolyTreeSpec16;

/// Metal DFlash2 TileQ8_0_K8 planar weights switch (STRATA_METAL_DF2_PLANAR_Q8_K8; default ON on
/// verified apple10-64g+ (non-Muse) and apple10-ultra-96g+ under autotune && !FORCE_M3, OFF elsewhere):
/// Packs eligible DFlash2 Q8_0 weights in-place (+0 B extra VRAM) as TileQ8_0_K8 on CPU during
/// DFlash2Drafter::load() and dispatches Apple10 dense_a10 TileQ8_0_K8 kernels.
/// Requires Apple10 Metal 4 MPP + metal_dense_a10_enabled() + !metal_force_m3_enabled().
bool metal_df2_planar_q8_k8_flag_on() noexcept;
bool metal_df2_planar_q8_k8_enabled() noexcept;
void metal_df2_planar_q8_k8_set_override(int v) noexcept;
}

namespace strata::poly::metal_detail {

struct MetalHwTopo;

/// True when running on Apple10 GPU hardware (mirrors hw_topo().is_apple10).
bool df2_is_apple10() noexcept;

/// Inline Metal 4 MSL sources for the split-planar Q8_0 COOP_K4 DFlash2 GEMM libraries.
const std::string& df2_a10_source();
const std::string& df2_a10_v2_source();

/// Opt-in toggles & test overrides (-1 = env, 0 = force off, 1 = force on).
bool df2_a10_enabled() noexcept;
void df2_a10_set_override(int v) noexcept;

/// Apple10 split-planar Q4_0 COOP_K4 DFlash2 GEMM (default ON for MuseGlimmer kQ4_0 drafters
/// on apple10-64g+ / apple10-ultra-96g+ via metal_tier_defaults_now().df2_a10_q4 + test override).
const std::string& df2_a10_q4_source();
bool df2_a10_q4_enabled() noexcept;
void df2_a10_q4_set_override(int v) noexcept;
bool df2_a10_q4_compile_all_pipelines() noexcept;
bool df2_a10_q4_tm64_flag_on() noexcept;
bool df2_a10_q4_tm64_pipeline_probed() noexcept;
int df2_q4_occ_route_mode() noexcept;
void df2_q4_occ_route_set_override(int v) noexcept;
bool df2_a10_gemm_q4(const void* const* w_q, const void* const* w_d, const void* x_h,
                     float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                     void* stream);
/// Wide-M (ncols >= 17) split-planar Q4_0 COOP_K4 GEMM: tm_override = 0 (auto), 32 (32_32_k4), 64 (64_32_k4).
bool df2_a10_gemm_q4_ctx(const void* const* w_q, const void* const* w_d, const void* x_h,
                         float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                         int tm_override, void* stream);

int df2_q8_v2_mode() noexcept;
int df2_q8_v2_flag_val() noexcept;
void df2_q8_v2_set_override(int v) noexcept;

bool df2_conv_vec_enabled() noexcept;
void df2_conv_vec_set_override(int v) noexcept;

bool df2_kv_fp16_enabled() noexcept;
void df2_kv_fp16_set_override(int v) noexcept;

/// Lazy Split-K scratch accounting and arrival counter verification.
size_t df2_a10_scratch_allocated_bytes() noexcept;
bool df2_a10_tile_arrive_all_zero() noexcept;

/// Pipeline compilation checks for Metal 4 libraries (returns false on non-Apple10 or compiler failure).
bool df2_a10_compile_all_pipelines() noexcept;
bool df2_a10_v2_compile_all_pipelines() noexcept;

/// Selected config labels for policy tests.
const char* df2_a10_pick_label(int n_in, int total_rows) noexcept;
const char* df2_a10_v2_pick_label(int mode, int n_in, int total_rows, int ncols) noexcept;

/// DFlash2 Apple10 split-planar Q8_0 COOP_K4 GEMM dispatchers (v1: ncols = 4..16; v2: ncols = 17..32).
bool df2_a10_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                     float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                     void* stream);
bool df2_a10_gemm_q8_cfg_sk(const void* const* w_q, const void* const* w_d, const void* x_h,
                            float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                            int tn, int k_sg, int sk, void* stream);
bool df2_a10_v2_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                        float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                        int mode, void* stream);
bool df2_a10_v2_gemm_q8_explicit(const void* const* w_q, const void* const* w_d, const void* x_h,
                                 float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                                 int kind, int tn, int k_sg, int sk, void* stream);

/// Raw kernel wrappers from dflash2.metal for direct parity tests (cross-chip: Apple9 & Apple10).
void df2_f32_to_half_raw(const float* src, void* dst_h, int64_t total, void* stream);
void df2_rms_quant_raw(const float* h, const float* gamma, float* xn_out, void* xq_out, float* xd_out,
                       void* xh_out, int N, float eps, int ncols, void* stream);
void df2_conv_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                        float* xc_out, void* xq_out, float* xd_out, void* xh_out,
                        int H, int group, int B, int blk_len, void* stream);
void df2_conv_rms_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                            float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                            void* xq_out, float* xd_out, void* xh_out, int B, int blk_len, bool use_vec,
                            void* stream);
void df2_swiglu_quant_raw(const float* gate, const float* up, float* out_f, void* xq_out, float* xd_out,
                          void* xh_out, int I, int B, void* stream);
void df2_attn_merge_raw(const float* part, const int32_t* s_dev, float* ao_out, void* xq_out, float* xd_out,
                        void* xh_out, int win, int n_heads, int n_kv, int q_tiles, int B, int n_slots,
                        void* stream);

/// Baseline planar Q8_0 / Q4_0 quantization and GEMM launchers from dflash2.metal for parity & A/B checks.
void df2_baseline_quant_rows(const float* x, int n_in, void* xq, float* xd, int ncols, void* stream);
void df2_baseline_gemm_q8(const void* const* w_q, const void* const* w_d, const void* xq, const float* xd,
                          float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                          const char* kname, void* stream);
void df2_baseline_gemm_q4(const void* const* w_q, const void* const* w_d, const void* xq, const float* xd,
                          float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                          const char* kname, void* stream);

/// Pure selector for planar Q8_0 DFlash2 GEMM kernel and launch geometry (verified Apple9 + Apple10 tiers,
/// plus optional pure MSL 3.1 Apple7/8/9 generalization when m3_ops_opt == true).
const char* df2_gemm_q8_kernel_name(const MetalHwTopo& topo, uint64_t ram_bytes, int env, bool autotune,
                                    bool optimize, int ncols, int n_in, int total_rows, bool all_mult8,
                                    uint32_t* rows_per_tg_out = nullptr,
                                    uint32_t* threads_out = nullptr,
                                    bool m3_ops_opt = false) noexcept;

/// Pure selector for pure MSL 3.1 16-col 256-K planar Q4_0 MMA (`df2_gemm_q4_mma32_r16`).
/// Default ON strictly on verified apple9-m3-24g when autotune && optimize && df2_q4_fast;
/// explicit STRATA_METAL_DF2_MMA=1 allows opt-in on any Apple GPU; =0 rolls back to ctx_mma.
bool df2_gemm_q4_r16_enabled_for(const MetalHwTopo& topo, int df2_mma_env, bool autotune,
                                 bool optimize, bool df2_q4_fast, int ncols, int n_in,
                                 bool all_mult8) noexcept;

/// Opt-in Apple10 solo attention MPP and fast Tree16 selector toggles & test overrides (ALL default OFF = 0).
const std::string& df2_attn_mpp_source();
bool df2_attn_mpp_enabled() noexcept;
void df2_attn_mpp_set_override(int v) noexcept;
bool df2_attn_mpp_compile_pipeline() noexcept;

bool df2_select_fast_enabled() noexcept;
void df2_select_fast_set_override(int v) noexcept;
const char* df2_select_tree16_kernel_name(bool codebook_q4, int n4, int n5, int n6, int n7) noexcept;

/// Tier-aware wide-row planar Q6_K_N8 draft-head dispatch toggle & test hook
/// (STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE; default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE=1).
bool df2_head_q6k_n8_wide_flag_on() noexcept;
bool df2_head_q6k_n8_wide_enabled() noexcept;
void df2_head_q6k_n8_wide_set_override(int v) noexcept;

/// Tier-aware vectorized float4 Top-16 partition/merge toggle & test hook
/// (STRATA_METAL_DF2_TOPK_VEC4; default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE=1).
bool df2_topk_vec4_enabled() noexcept;
void df2_topk_vec4_set_override(int v) noexcept;
void df2_test_topk_raw(const float* logits, int n, int stride, int rows, const int32_t* idx_map,
                       void* topscratch, float* topval, int32_t* toptok, bool use_vec4, void* stream);

/// Dynamic 2-segment contiguous-offset Qwen4 DFlash2 LM head slice policy & test hooks
/// (tier-default ON strictly on apple10-ultra-96g+ non-Muse under autotune && !FORCE_M3; +0 env switches).
bool df2_head_slice_2seg_flag_on() noexcept;
bool df2_head_slice_2seg_enabled() noexcept;
void df2_head_slice_2seg_set_override(int v) noexcept;
void df2_test_topk_2seg(const float* seg0_logits, int n0, const float* seg1_logits, int n1,
                        int v_tail, int rows, void* topscratch, float* topval, int32_t* toptok,
                        void* stream);

/// Dynamic 2-segment Qwen4 2-bit draft_head_screen_topk slice policy & test hooks
/// (tier-default ON strictly on apple10-64g+ non-Muse under autotune && !FORCE_M3; +0 env switches).
bool df2_screen_slice_flag_on() noexcept;
bool df2_screen_slice_enabled() noexcept;
void df2_screen_slice_set_override(int v) noexcept;

/// Direct solo FP16 KV attention partition dispatchers (Apple10 MPP vs legacy reference, with optional n_spec/tag).
bool df2_test_attn_part_f16_mpp(const float* q, const void* kring, const void* vring,
                                const float* kblk, const float* vblk,
                                const int32_t* s_dev, const int64_t* tag, const int32_t* ep_dev,
                                const float* spec_k, const float* spec_v, float* part,
                                int ring_slots, int window, int n_heads, int n_kv, int n_blk,
                                int is_causal, int n_spec, void* stream);
void df2_test_attn_part_f16_ref(const float* q, const void* kring, const void* vring,
                                const float* kblk, const float* vblk,
                                const int32_t* s_dev, const int64_t* tag, const int32_t* ep_dev,
                                const float* spec_k, const float* spec_v, float* part,
                                int ring_slots, int window, int n_heads, int n_kv, int n_blk,
                                int is_causal, int n_spec, void* stream);

/// Direct Metal dispatcher for `df2_select_tree16_fast_{bf16,q4}` (parallelized fast Tree16 selector).
void dispatch_df2_select_tree16_fast_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, PolyTreeSpec16* out_tree16, int64_t vocab_size,
    int rank, int rows, int max_width, int target_nodes,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream,
    const int32_t* draw_meta = nullptr, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr);

/// CPU BF16 -> TileQ8_0_K8 quantizer/packer (bit-exact with BF16->GGML Q8_0 + repack_q8_0_to_k8_cpu).
void df2_bf16_to_tile_q8_k8_cpu(const uint16_t* src_bf16, uint8_t* dst_k8, int64_t rows, int64_t cols);

/// Direct TileQ8_0_K8 DFlash2 GEMM dispatcher for parity & ICB tests (1..3 mats, any ncols >= 1).
bool df2_test_planar_q8_k8_gemm(const void* const* ws, const void* x_h, const float* x_f32,
                                float* const* ys, const int* n_outs, int n_mats, int n_in,
                                int ncols, bool allow_sk, void* stream);

}  // namespace strata::poly::metal_detail
