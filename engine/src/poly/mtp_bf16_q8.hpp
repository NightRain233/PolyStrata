// src/poly/mtp_bf16_q8.hpp - Opt-in load-time BF16 -> Q8_0 conversion for MTP draft layer routed experts
// (STRATA_POLY_MTP_BF16_TO_Q8=1, default OFF).
//
// In mixed-quant GGUFs where trunk routed experts are quantized (e.g. Q8_0) but the speculative draft layer
// (il >= n_layer_) stores routed experts in BF16 (type 30), native_mmvq_supported(30) is false so the draft layer
// cannot enter VRAM, forcing all_cached() = false. Quantizing draft-only BF16 routed experts to GGML Q8_0 (type 8)
// in host memory at load keeps target logits 0-ULP lossless (verified by blk.0..n_layer-1), halves draft expert
// footprint/bandwidth, and allows all_cached() = true across all backends.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

inline constexpr uint32_t kMtpTypeQ8_0 = 8u;
inline constexpr uint32_t kMtpTypeBF16 = 30u;
inline constexpr size_t kMtpQ8_0BlockElems = 32;
inline constexpr size_t kMtpQ8_0BlockBytes = 34;

/// Parse a boolean env string for STRATA_POLY_MTP_BF16_TO_Q8.
/// Truthy: "1", "true", "on", "yes" (case-insensitive, optional surrounding ASCII whitespace). Everything else is false.
inline bool mtp_bf16_to_q8_enabled_str(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    size_t len = std::strlen(raw);
    while (len > 0 && (raw[len - 1] == ' ' || raw[len - 1] == '\t' || raw[len - 1] == '\r' || raw[len - 1] == '\n')) {
        --len;
    }
    if (len == 0 || len > 4) return false;
    char buf[5] = {};
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        buf[i] = static_cast<char>(c);
    }
    return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 || std::strcmp(buf, "on") == 0 ||
           std::strcmp(buf, "yes") == 0;
}

/// True when STRATA_POLY_MTP_BF16_TO_Q8 is set to a truthy value, or auto-promoted by the active CUDA tier
/// default when unset/empty (default OFF on baseline and non-CUDA backends).
inline bool mtp_bf16_to_q8_enabled() noexcept {
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_MTP_BF16_TO_Q8"))
        return mtp_bf16_to_q8_enabled_str(v);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().mtp_bf16_to_q8;
#else
    return false;
#endif
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline size_t q8_0_row_bytes(size_t n_in) noexcept {
    return (n_in / kMtpQ8_0BlockElems) * kMtpQ8_0BlockBytes;
}

inline size_t q8_0_matrix_bytes(size_t n_in, size_t n_out) noexcept {
    return n_out * q8_0_row_bytes(n_in);
}

/// Quantize row-major BF16 [n_out, n_in] (n_in multiple of 32) into GGML Q8_0 blocks (2-byte IEEE fp16 scale d +
/// 32 int8_t quants = 34 bytes / 32 elements). Matches inkling2.cpp's quant_row_q8_0 rounding (amax / 127.0f).
/// Zero blocks emit d=0, qs={0}. Non-finite inputs (NaN/Inf) are zeroed and fp16 scale is capped at 65504.0f so
/// huge finite BF16 values never overflow fp16 d to +Inf or invoke UB in std::lrintf.
inline bool quant_bf16_rows_to_q8_0(const uint16_t* src, size_t n_in, size_t n_out, uint8_t* dst) noexcept {
    if ((n_in % kMtpQ8_0BlockElems) != 0) return false;
    if (n_in == 0 || n_out == 0) return true;
    if (!src || !dst) return false;
    constexpr float kMaxFp16Scale = 65504.0f;
    const size_t n_blocks = n_in / kMtpQ8_0BlockElems;
    const size_t row_bytes = n_blocks * kMtpQ8_0BlockBytes;
    for (size_t r = 0; r < n_out; ++r) {
        const uint16_t* row_src = src + r * n_in;
        uint8_t* row_dst = dst + r * row_bytes;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint16_t* in = row_src + b * kMtpQ8_0BlockElems;
            uint8_t* blk = row_dst + b * kMtpQ8_0BlockBytes;
            float x[kMtpQ8_0BlockElems];
            float amax = 0.0f;
            for (size_t j = 0; j < kMtpQ8_0BlockElems; ++j) {
                float v = bf16_to_f32(in[j]);
                if (!std::isfinite(v)) v = 0.0f;
                x[j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0f) {
                std::memset(blk, 0, kMtpQ8_0BlockBytes);
                continue;
            }
            const float raw_scale = amax / 127.0f;
            const uint16_t dh = strata::quant::fp32_to_fp16(raw_scale > kMaxFp16Scale ? kMaxFp16Scale : raw_scale);
            const float d = strata::quant::fp16_to_fp32(dh);
            const float id = (d != 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
            std::memcpy(blk, &dh, 2);
            for (size_t j = 0; j < kMtpQ8_0BlockElems; ++j) {
                const float scaled = std::clamp(x[j] * id, -127.0f, 127.0f);
                const int q = static_cast<int>(std::lrintf(scaled));
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return true;
}

struct MtpBf16ToQ8Plan {
    bool active = false;
    bool conv_gate = false;
    bool conv_up = false;
    bool conv_down = false;
    size_t q8_gu_bytes = 0;
    size_t q8_d_bytes = 0;
    size_t off_gate = 0;
    size_t off_up = 0;
    size_t off_down = 0;
    size_t total_q8_bytes = 0;
    size_t orig_bf16_bytes = 0;
};

/// Decide whether layer `il` should convert BF16 routed expert tensors to Q8_0 in heap memory and compute the
/// 16-byte aligned layout inside Layer::exp_owned. Strictly restricted to draft layers (il >= n_layer).
inline MtpBf16ToQ8Plan plan_mtp_bf16_to_q8(
    bool enabled, int il, int n_layer, int n_expert, size_t ee, size_t ff,
    bool ungated, uint32_t gu_type, size_t gu_bytes, bool has_gate,
    uint32_t u_type, size_t u_bytes, bool has_up,
    uint32_t d_type, size_t d_bytes, bool has_down) noexcept {
    MtpBf16ToQ8Plan p{};
    if (!enabled || il < n_layer || n_expert <= 0 || ee == 0 || ff == 0 ||
        (ee % kMtpQ8_0BlockElems) != 0 || (ff % kMtpQ8_0BlockElems) != 0) {
        return p;
    }
    const size_t bf16_gu_bytes = ee * ff * sizeof(uint16_t);
    const size_t bf16_d_bytes = ff * ee * sizeof(uint16_t);
    p.conv_gate = has_gate && gu_type == kMtpTypeBF16 && gu_bytes == bf16_gu_bytes;
    p.conv_up = !ungated && has_up && u_bytes > 0 && u_type == kMtpTypeBF16 && u_bytes == bf16_gu_bytes;
    p.conv_down = has_down && d_type == kMtpTypeBF16 && d_bytes == bf16_d_bytes;
    if (!p.conv_gate && !p.conv_up && !p.conv_down) return p;

    const size_t ne = static_cast<size_t>(n_expert);
    p.q8_gu_bytes = q8_0_matrix_bytes(ee, ff);
    p.q8_d_bytes = q8_0_matrix_bytes(ff, ee);
    const auto align16 = [](size_t v) noexcept -> size_t { return (v + 15u) & ~size_t(15u); };
    size_t off = 0;
    if (p.conv_gate) {
        p.off_gate = off;
        off = align16(off + ne * p.q8_gu_bytes);
        p.orig_bf16_bytes += ne * bf16_gu_bytes;
    }
    if (p.conv_up) {
        p.off_up = off;
        off = align16(off + ne * p.q8_gu_bytes);
        p.orig_bf16_bytes += ne * bf16_gu_bytes;
    }
    if (p.conv_down) {
        p.off_down = off;
        off = align16(off + ne * p.q8_d_bytes);
        p.orig_bf16_bytes += ne * bf16_d_bytes;
    }
    p.total_q8_bytes = off;
    p.active = true;
    return p;
}

}  // namespace strata::poly
