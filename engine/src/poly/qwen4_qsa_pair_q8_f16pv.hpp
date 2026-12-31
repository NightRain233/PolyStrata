// src/poly/qwen4_qsa_pair_q8_f16pv.hpp - Internal interface for 3-CTA/SM FP16-acc PV paired Q8_0
// QSA prompt attention with half-HD pipelined staging and overflow-safe uniform softmax re-anchoring
// (sm_80+/sm_89/sm_120a CUDA). Pure C++17 header (zero CUDA, OS, or heavy headers).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct QsaPairQ8F16PvArgs {
    const float* q = nullptr;
    const int8_t* k_qs = nullptr;
    const uint16_t* k_sc = nullptr;
    const int8_t* v_qs = nullptr;
    const uint16_t* v_sc = nullptr;
    size_t q8_cs = 0;
    size_t q8_ss = 0;
    const int8_t* pfx_k_qs = nullptr;
    const uint16_t* pfx_k_sc = nullptr;
    const int8_t* pfx_v_qs = nullptr;
    const uint16_t* pfx_v_sc = nullptr;
    int64_t pfx_len = 0;
    const int32_t* sel_ids = nullptr;
    const int32_t* sel_count = nullptr;
    int sel_cap = 0;
    int rows = 0;
    int n_head = 0;
    int n_kv = 0;
    int ring = 0;
    float scale_log2 = 0.0f;
    float* out = nullptr;
    const float* qg = nullptr;
    void* q8_out = nullptr;
    int8_t* q8p_codes = nullptr;
    float* q8p_scales = nullptr;
    int64_t q8p_sc_ld = 0;
    int q8p_row_off = 0;
    bool qg_bf16 = false;
};

bool q4_qsa_pair_q8_f16pv_enabled() noexcept;
void q4_qsa_pair_q8_f16pv_override(int mode) noexcept;
bool q4_qsa_dispatch_pair_q8_f16pv(const QsaPairQ8F16PvArgs& a, bool has_pfx, int dev, void* stream);

}  // namespace strata::poly
