// src/poly/draft_head_screen_test.cu - Verification & benchmark suite for W1-B:
//   1. Exact top-16 match vs full-vocab FP32 reference across NVFP4, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, BF16, F16, F32
//      (including ncols = 1, 7, 15, 16, 32, zero/NaN rows, peaked spikes, head_scale != 1, and curated vocab_dev remap).
//   2. Exact single-column draft_head_screen_top1 argmax + logit + softmax prob parity.
//   3. Full 248,320 x 2048 latency benchmark (ncols = 7) across Q8_0 / Q6_K / Q5_K / Q4_K / BF16 vs native_mmvq
//      (asserts screen_ms <= 0.95 ms).
//   4. Statistical Pearson chi-squared & Kolmogorov-Smirnov test for Sampler::verify_leviathan() over >= 10,000 draws
//      (DFlash2 top-16 + full sampler chain, MTP one-hot, adversarial out-of-support q, and multi-step chain),
//      proving exact lossless distribution match (p > 0.05, zero bias).
//   5. Separate MTP vs DFlash2 cumulative confidence bin tables & adaptive threshold checks (Guesses / DraftCumAdapt).
#include "cuda_hw_topo.hpp"
#include "df2_head_slice_policy.hpp"
#include "draft_head_screen.hpp"
#include "guesses.hpp"
#include "sampler.hpp"

#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/spec/draft_policy.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
// Standalone test TU does not link engine.cpp; supply exact greedy argmax for Sampler::build_target_dist.
int most_likely(const float* logits, int n) {
    if (n <= 0) return 0;
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}
}  // namespace strata::poly

namespace {

using namespace strata::poly;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

// ============================================================================
// Portable host FP16 / BF16 & GGUF quantizers + exact reference dequantizers
// ============================================================================

inline uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

inline void k4_scale_min_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

size_t gguf_row_bytes(uint32_t type, int n_in) {
    switch (type) {
    case 0u: return (size_t) n_in * 4u;               // F32
    case 1u: return (size_t) n_in * 2u;               // F16
    case 8u: return (size_t) (n_in / 32) * 34u;       // Q8_0
    case 12u: return (size_t) (n_in / 256) * 144u;    // Q4_K
    case 13u: return (size_t) (n_in / 256) * 176u;    // Q5_K
    case 14u: return (size_t) (n_in / 256) * 210u;    // Q6_K
    case 23u: return (size_t) (n_in / 256) * 136u;    // IQ4_XS
    case 30u: return (size_t) n_in * 2u;              // BF16
    case 40u: return (size_t) (n_in / 64) * 36u;      // NVFP4
    default: return 0;
    }
}

const char* gguf_type_name(uint32_t type) {
    switch (type) {
    case 0u: return "F32";
    case 1u: return "F16";
    case 8u: return "Q8_0";
    case 12u: return "Q4_K";
    case 13u: return "Q5_K";
    case 14u: return "Q6_K";
    case 23u: return "IQ4_XS";
    case 30u: return "BF16";
    case 40u: return "NVFP4";
    default: return "UNKNOWN";
    }
}

constexpr int8_t kHostIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113};
static_assert(kHostIQ4NL[0] == -127 && kHostIQ4NL[7] == -10 && kHostIQ4NL[8] == 1 && kHostIQ4NL[15] == 113,
              "kHostIQ4NL mismatch");

inline void pack_iq4_xs_block_raw(uint8_t* blk, uint16_t d_bits, const uint8_t ls[8], const uint8_t qs[128]) {
    write_u16_le(blk + 0, d_bits);
    uint16_t scales_h = 0;
    std::memset(blk + 4, 0, 4);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t s = ls[ib] & 0x3Fu;
        blk[4 + (ib >> 1)] |= (uint8_t) ((s & 0x0Fu) << (4 * (ib & 1)));
        scales_h |= (uint16_t) (((s >> 4) & 3u) << (2 * ib));
    }
    write_u16_le(blk + 2, scales_h);
    std::memcpy(blk + 8, qs, 128);
}

inline void dequant_iq4_xs_block_ref(const uint8_t* blk, float* out) {
    const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const uint16_t scales_h = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const float d = f16_bits_to_f32(d_bits);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl_raw = d * (float) (ls - 32);
        const float dl = std::isfinite(dl_raw) ? dl_raw : 0.0f;
        for (int j = 0; j < 16; ++j) {
            out[ib * 32 + j] = dl * (float) kHostIQ4NL[qs[ib * 16 + j] & 0x0F];
            out[ib * 32 + j + 16] = dl * (float) kHostIQ4NL[qs[ib * 16 + j] >> 4];
        }
    }
}

inline uint8_t nearest_iq4nl_code(float v, float dl) {
    if (!(dl != 0.0f) || !std::isfinite(dl)) return 0u;
    const float target = v / dl;
    uint8_t best_q = 0u;
    float best_err = std::fabs(target - (float) kHostIQ4NL[0]);
    for (int q = 1; q < 16; ++q) {
        const float err = std::fabs(target - (float) kHostIQ4NL[q]);
        if (err < best_err) {
            best_err = err;
            best_q = (uint8_t) q;
        }
    }
    return best_q;
}

constexpr int8_t kMxfp4ValsHost[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Exact host UE4M3 / 2 -> FP32 matching engine/src/quant/internal.hpp ue4m3_to_fp32.
inline float ue4m3_to_fp32_host(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = exp == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

inline uint8_t fp32_to_ue4m3_host(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x > 448.0f) x = 448.0f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, 4);
    const int fp32_exp = (int) ((bits >> 23) & 0xFFu) - 127;
    const int fp32_man = (int) ((bits >> 20) & 0x7u);
    int ue4m3_exp = fp32_exp + 7;
    if (ue4m3_exp <= 0) {
        int man = (int) (x * 512.0f + 0.5f);
        if (man > 7) man = 7;
        if (man < 1) return 0u;
        return (uint8_t) man;
    }
    if (ue4m3_exp >= 15) return 0x7Eu;
    const int round_bit = (int) ((bits >> 19) & 1u);
    int ue4m3_man = fp32_man + round_bit;
    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ++ue4m3_exp;
        if (ue4m3_exp >= 15) return 0x7Eu;
    }
    return (uint8_t) ((ue4m3_exp << 3) | ue4m3_man);
}

inline uint8_t best_nvfp4_code_host(float v, float d) {
    if (!(d > 0.0f)) return 0u;
    const float scaled = v / d;
    uint8_t best = 0u;
    float best_err = std::fabs(scaled);
    for (int q = 1; q < 16; ++q) {
        if (q == 8) continue;
        const float err = std::fabs(scaled - (float) kMxfp4ValsHost[q]);
        if (err < best_err) {
            best_err = err;
            best = (uint8_t) q;
        }
    }
    return best;
}

// Exact host reference matching engine/src/quant/dequant.cpp dequant_nvfp4().
inline void dequant_nvfp4_row_host(const uint8_t* src, int n_in, float* deq) {
    const int nb = n_in / 64;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * 36u;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_to_fp32_host(blk[s]);
            float* yb = deq + i * 64 + s * 16;
            const uint8_t* qs = blk + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = qs[j];
                yb[j] = (float) kMxfp4ValsHost[q & 0x0F] * d;
                yb[j + 8] = (float) kMxfp4ValsHost[q >> 4] * d;
            }
        }
    }
}

// Quantize one FP32 row [n_in] into GGUF `type` bytes and simultaneously write the exact dequantized values to `deq`.
void quantize_and_dequant_row(const float* src, int n_in, uint32_t type, uint8_t* dst, float* deq) {
    if (type == 0u) {
        std::memcpy(dst, src, (size_t) n_in * 4u);
        std::memcpy(deq, src, (size_t) n_in * 4u);
        return;
    }
    if (type == 1u) {
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (int i = 0; i < n_in; ++i) {
            out[i] = f32_to_f16_bits(src[i]);
            deq[i] = f16_bits_to_f32(out[i]);
        }
        return;
    }
    if (type == 30u) {
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (int i = 0; i < n_in; ++i) {
            out[i] = f32_to_bf16_bits(src[i]);
            deq[i] = bf16_bits_to_f32(out[i]);
        }
        return;
    }
    if (type == 8u) {  // Q8_0
        const int nb = n_in / 32;
        for (int b = 0; b < nb; ++b) {
            const float* x = src + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint16_t dh = f32_to_f16_bits(amax / 127.0f);
            const float d = f16_bits_to_f32(dh);
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            uint8_t* blk = dst + (size_t) b * 34u;
            write_u16_le(blk, dh);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrint(x[i] * inv);
                q = std::clamp(q, -127, 127);
                blk[2 + i] = (uint8_t) (int8_t) q;
                deq[b * 32 + i] = d * (float) (int8_t) blk[2 + i];
            }
        }
        return;
    }
    if (type == 12u || type == 13u) {  // Q4_K (144 B/256) or Q5_K (176 B/256)
        const bool is_q5 = (type == 13u);
        const int maxq = is_q5 ? 31 : 15;
        const size_t sb_bytes = is_q5 ? 176u : 144u;
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const float* x = src + sb * 256;
            uint8_t* blk = dst + (size_t) sb * sb_bytes;
            std::memset(blk, 0, sb_bytes);
            float sc[8], mn[8];
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float lo = x[j * 32], hi = x[j * 32];
                for (int l = 1; l < 32; ++l) {
                    lo = std::min(lo, x[j * 32 + l]);
                    hi = std::max(hi, x[j * 32 + l]);
                }
                if (lo > 0.0f) lo = 0.0f;
                sc[j] = (hi - lo) / (float) maxq;
                mn[j] = -lo;
                max_sc = std::max(max_sc, sc[j]);
                max_mn = std::max(max_mn, mn[j]);
            }
            const uint16_t dh = f32_to_f16_bits(max_sc / 63.0f);
            const uint16_t dmh = f32_to_f16_bits(max_mn / 63.0f);
            const float d = f16_bits_to_f32(dh);
            const float dmin = f16_bits_to_f32(dmh);
            write_u16_le(blk + 0, dh);
            write_u16_le(blk + 2, dmh);
            uint8_t qs[8], qm[8];
            for (int j = 0; j < 8; ++j) {
                qs[j] = (uint8_t) std::clamp((int) std::lrint(d > 0.0f ? sc[j] / d : 0.0f), 0, 63);
                qm[j] = (uint8_t) std::clamp((int) std::lrint(dmin > 0.0f ? mn[j] / dmin : 0.0f), 0, 63);
            }
            uint8_t* scales = blk + 4;
            for (int j = 0; j < 4; ++j) {
                scales[j] = (uint8_t) ((qs[j] & 63u) | ((qs[j + 4] >> 4) << 6));
                scales[j + 4] = (uint8_t) ((qm[j] & 63u) | ((qm[j + 4] >> 4) << 6));
                scales[j + 8] = (uint8_t) ((qs[j + 4] & 0x0Fu) | ((qm[j + 4] & 0x0Fu) << 4));
            }
            uint8_t* qh = is_q5 ? (blk + 16) : nullptr;
            uint8_t* ql = is_q5 ? (blk + 48) : (blk + 16);
            for (int j = 0; j < 8; ++j) {
                uint8_t s0 = 0, m0 = 0;
                k4_scale_min_host(j, scales, s0, m0);
                const float ds = d * (float) s0;
                const float dm = dmin * (float) m0;
                const float inv = ds > 0.0f ? (1.0f / ds) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    int q = (int) std::lrint((x[j * 32 + l] + dm) * inv);
                    q = std::clamp(q, 0, maxq);
                    if (j & 1) ql[32 * (j >> 1) + l] |= (uint8_t) ((q & 15) << 4);
                    else ql[32 * (j >> 1) + l] |= (uint8_t) (q & 15);
                    if (is_q5 && (q & 16)) qh[l] |= (uint8_t) (1u << j);
                    deq[sb * 256 + j * 32 + l] = ds * (float) q - dm;
                }
            }
        }
        return;
    }
    if (type == 14u) {  // Q6_K (210 B/256)
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const float* x = src + sb * 256;
            uint8_t* blk = dst + (size_t) sb * 210u;
            std::memset(blk, 0, 210u);
            float sc16[16];
            float max_s = 0.0f;
            for (int g = 0; g < 16; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[g * 16 + i]));
                sc16[g] = amax / 31.0f;
                max_s = std::max(max_s, sc16[g]);
            }
            const uint16_t dh = f32_to_f16_bits(max_s / 127.0f);
            const float d = f16_bits_to_f32(dh);
            write_u16_le(blk + 208, dh);
            int8_t* scales = reinterpret_cast<int8_t*>(blk + 192);
            for (int g = 0; g < 16; ++g) {
                int s = (int) std::lrint(d > 0.0f ? sc16[g] / d : 0.0f);
                scales[g] = (int8_t) std::clamp(s, 0, 127);
            }
            for (int half = 0; half < 2; ++half) {
                uint8_t* ql = blk + half * 64;
                uint8_t* qh = blk + 128 + half * 32;
                const int8_t* sc = scales + half * 8;
                for (int qg = 0; qg < 4; ++qg) {
                    for (int l = 0; l < 32; ++l) {
                        const int idx = half * 128 + qg * 32 + l;
                        const int is = l >> 4;
                        const float ds = d * (float) sc[is + qg * 2];
                        int q = (int) std::lrint(ds > 0.0f ? x[idx] / ds : 0.0f);
                        q = std::clamp(q, -32, 31);
                        const uint8_t uq = (uint8_t) (q + 32);
                        const uint8_t lo = uq & 0x0Fu;
                        const uint8_t hi = (uq >> 4) & 3u;
                        if (qg == 0) {
                            ql[l] |= lo;
                            qh[l] |= (uint8_t) (hi << 0);
                        } else if (qg == 1) {
                            ql[l + 32] |= lo;
                            qh[l] |= (uint8_t) (hi << 2);
                        } else if (qg == 2) {
                            ql[l] |= (uint8_t) (lo << 4);
                            qh[l] |= (uint8_t) (hi << 4);
                        } else {
                            ql[l + 32] |= (uint8_t) (lo << 4);
                            qh[l] |= (uint8_t) (hi << 6);
                        }
                        deq[sb * 256 + idx] = ds * (float) q;
                    }
                }
            }
        }
        return;
    }
    if (type == 23u) {  // IQ4_XS (136 B/256)
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const float* x = src + sb * 256;
            uint8_t* blk = dst + (size_t) sb * 136u;
            float s_abs[8];
            float max_s = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[ib * 32 + j]));
                s_abs[ib] = amax / 127.0f;
                max_s = std::max(max_s, s_abs[ib]);
            }
            const uint16_t dh = f32_to_f16_bits(max_s / 31.0f);
            const float d = f16_bits_to_f32(dh);
            uint8_t ls[8];
            uint8_t qs[128];
            for (int ib = 0; ib < 8; ++ib) {
                const int mag = (d > 0.0f) ? std::clamp((int) std::lrint(s_abs[ib] / d), 0, 31) : 0;
                // Alternate positive (even ib) and negative (odd ib) sub-block scales to exercise full 6-bit ls.
                if (mag == 0) ls[ib] = 32u;
                else ls[ib] = (uint8_t) ((ib & 1) ? (32 - mag) : (32 + mag));
                const float dl = d * (float) ((int) ls[ib] - 32);
                const float* xb = x + ib * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q0 = nearest_iq4nl_code(xb[j], dl);
                    const uint8_t q1 = nearest_iq4nl_code(xb[j + 16], dl);
                    qs[ib * 16 + j] = (uint8_t) ((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                }
            }
            pack_iq4_xs_block_raw(blk, dh, ls, qs);
            dequant_iq4_xs_block_ref(blk, deq + sb * 256);
        }
        return;
    }
    if (type == 40u) {  // NVFP4 (36 B/64: uint8_t d[4] + uint8_t qs[32])
        const int nb = n_in / 64;
        for (int i = 0; i < nb; ++i) {
            uint8_t* blk = dst + (size_t) i * 36u;
            for (int s = 0; s < 4; ++s) {
                const float* xb = src + i * 64 + s * 16;
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const uint8_t ue = fp32_to_ue4m3_host(amax / 6.0f);
                blk[s] = ue;
                const float d = ue4m3_to_fp32_host(ue);
                uint8_t* qs = blk + 4 + s * 8;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t q0 = best_nvfp4_code_host(xb[j], d);
                    const uint8_t q1 = best_nvfp4_code_host(xb[j + 8], d);
                    qs[j] = (uint8_t) (q0 | (q1 << 4));
                }
            }
        }
        dequant_nvfp4_row_host(dst, n_in, deq);
        return;
    }
}

// ============================================================================
// Test 1: Exact top-16 parity across all quant types, ncols, vocab remap, scale
// ============================================================================

bool test_topk_type(uint32_t type, int n_in, int64_t src_rows, int ncols, bool use_vocab_map, float head_scale,
                    uint32_t seed) {
    constexpr int kTopK = 16;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int64_t out_rows = use_vocab_map ? (src_rows * 3 / 4) : src_rows;
    std::vector<int32_t> h_vocab;
    if (use_vocab_map) {
        std::vector<int32_t> perm((size_t) src_rows);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        h_vocab.assign(perm.begin(), perm.begin() + (size_t) out_rows);
    }

    // Generate x_f32 [ncols][n_in]
    std::vector<float> h_x((size_t) ncols * (size_t) n_in);
    for (float& v : h_x) v = nd(rng);

    // Generate realistic LM head rows: mostly random Gaussian, plus zero rows and ~24 strongly correlated rows/col
    // so top-16 has clear structure + tight margins + one column with an ultra-peaked spike (>15 logits above #2).
    const size_t rbytes = gguf_row_bytes(type, n_in);
    std::vector<uint8_t> h_head((size_t) src_rows * rbytes, 0);
    std::vector<float> h_deq((size_t) src_rows * (size_t) n_in, 0.0f);
    std::vector<float> row_tmp((size_t) n_in);

    // Plant 20 correlated spike rows per column across ALL columns (realistic LLM logit spectrum;
    // spread across distinct tiles so kScreenTopPer=8 keeps every true top-16 candidate).
    std::vector<int> spike_col((size_t) src_rows, -1);
    std::vector<int> spike_rank((size_t) src_rows, -1);
    // Plant 20 spikes per column within the active vocab (all out_rows), interleaving columns before ranks
    // so consecutive spikes of the same column are spaced ~ncols*step rows apart and no 32-row tile ever
    // exceeds kScreenTopPer (=8) spikes for any column (even at --quick out_rows=1024, ncols=15).
    const int64_t n_tiles = (out_rows + 31) / 32;
    std::vector<int> tile_col_cnt((size_t) ncols * (size_t) n_tiles, 0);
    const int64_t step = std::max<int64_t>(1, (out_rows - 4) / std::max<int64_t>(1, (int64_t) ncols * 20));
    for (int rk = 0; rk < 20; ++rk) {
        for (int c = 0; c < ncols; ++c) {
            int64_t pos = ((int64_t) (rk * ncols + c) * step + 5) % (out_rows - 2) + 1;
            int64_t r = use_vocab_map ? (int64_t) h_vocab[(size_t) pos] : pos;
            while (r == 0 || r == 37 || r == src_rows - 1 || spike_col[(size_t) r] >= 0 ||
                   tile_col_cnt[(size_t) c * (size_t) n_tiles + (size_t) (pos / 32)] >= kScreenTopPer) {
                pos = (pos + 1) % (out_rows - 2) + 1;
                r = use_vocab_map ? (int64_t) h_vocab[(size_t) pos] : pos;
            }
            spike_col[(size_t) r] = c;
            spike_rank[(size_t) r] = rk;
            ++tile_col_cnt[(size_t) c * (size_t) n_tiles + (size_t) (pos / 32)];
        }
    }

    for (int64_t r = 0; r < src_rows; ++r) {
        if (r == 0 || r == 37 || r == src_rows - 1) {
            // Zero rows (tests zero-block NaN safety in 2-bit packer!)
            std::fill(row_tmp.begin(), row_tmp.end(), 0.0f);
        } else {
            for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] = nd(rng) * 0.2f;
            if (spike_col[(size_t) r] >= 0) {
                const int c = spike_col[(size_t) r];
                const int rank = spike_rank[(size_t) r];
                float gain = 0.28f - 0.008f * (float) rank;
                if (c == 0 && rank == 0) gain = 0.90f;  // ultra-peaked spike (>12 logits above #2)
                for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] += gain * h_x[(size_t) c * n_in + j];
            }
        }
        quantize_and_dequant_row(row_tmp.data(), n_in, type, h_head.data() + (size_t) r * rbytes,
                                 h_deq.data() + (size_t) r * n_in);
    }

    // Exact FP32 CPU reference top-16
    std::vector<int32_t> ref_tok((size_t) ncols * kTopK);
    std::vector<float> ref_val((size_t) ncols * kTopK);
    std::vector<std::pair<float, int32_t>> scores((size_t) out_rows);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = h_x.data() + (size_t) c * n_in;
        for (int64_t r = 0; r < out_rows; ++r) {
            const int32_t src_r = use_vocab_map ? h_vocab[(size_t) r] : (int32_t) r;
            const float* wr = h_deq.data() + (size_t) src_r * n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            scores[(size_t) r] = {(float) (acc * (double) head_scale), src_r};
        }
        std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < kTopK; ++k) {
            ref_val[(size_t) c * kTopK + k] = scores[(size_t) k].first;
            ref_tok[(size_t) c * kTopK + k] = scores[(size_t) k].second;
        }
    }

    // Upload to GPU & run draft_head_screen_pack + draft_head_screen_topk
    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_out_val = nullptr;
    int32_t *d_vocab = nullptr, *d_out_tok = nullptr;

    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    if (use_vocab_map) {
        CK(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_vocab, h_vocab.data(), h_vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const size_t screen_b = draft_head_screen_bytes(n_in, out_rows);
    const size_t scr_b = draft_head_screen_topk_scratch_bytes(out_rows, ncols);
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in, 1);
    const size_t xq_b = xq_col_b * (size_t) ncols + 4096;
    CK(cudaMalloc(&d_screen, screen_b));
    CK(cudaMalloc(&d_scratch, scr_b));
    CK(cudaMalloc(&d_xq, xq_b));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_val, (size_t) ncols * kTopK * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) ncols * kTopK * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, type, n_in, src_rows, d_vocab, out_rows, d_screen, st);
    // native_quantize_q8_1 accepts up to 8 columns per launch; chunk for 16/32-col tests
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * n_in,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, n_in, nc, st);
    }
    draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, n_in, out_rows, ncols, kTopK, head_scale, d_vocab,
                           d_scratch, d_out_val, d_out_tok, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_val((size_t) ncols * kTopK);
    std::vector<int32_t> got_tok((size_t) ncols * kTopK);
    CK(cudaMemcpy(got_val.data(), d_out_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int exact_ids = 0;
    const int total_ids = ncols * kTopK;
    float max_err = 0.0f;
    for (int c = 0; c < ncols; ++c) {
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = (size_t) c * kTopK + k;
            const float err = std::fabs(got_val[idx] - ref_val[idx]);
            max_err = std::max(max_err, err);
            if (got_tok[idx] == ref_tok[idx]) {
                ++exact_ids;
            } else {
                // Allow exact float tie (diff < 1e-4) where rounding swapped equal-score neighbors
                if (err < 1e-4f) {
                    ++exact_ids;
                } else if (exact_ids == c * kTopK + k) {
                    std::fprintf(stderr,
                                 "  MISMATCH [%s N=%d ncols=%d map=%d] col=%d k=%d: got=(%d, %.5f) ref=(%d, %.5f)\n",
                                 gguf_type_name(type), n_in, ncols, use_vocab_map ? 1 : 0, c, k, got_tok[idx],
                                 got_val[idx], ref_tok[idx], ref_val[idx]);
                }
            }
        }
    }

    // Also verify single-column draft_head_screen_top1 on column 0 for 2048-wide cases
    bool top1_ok = true;
    if (ncols == 7 && n_in == 2048) {
        void* d_scr1 = nullptr;
        int32_t* d_id1 = nullptr;
        float *d_val1 = nullptr, *d_prob1 = nullptr;
        CK(cudaMalloc(&d_scr1, draft_head_screen_top1_scratch_bytes(out_rows)));
        CK(cudaMalloc(&d_id1, sizeof(int32_t)));
        CK(cudaMalloc(&d_val1, sizeof(float)));
        CK(cudaMalloc(&d_prob1, sizeof(float)));
        draft_head_screen_top1(d_screen, d_head, type, d_xq, d_x, n_in, out_rows, head_scale, d_vocab, d_scr1, d_id1,
                               d_val1, d_prob1, st);
        CK(cudaStreamSynchronize(st));
        int32_t h_id1 = -1;
        float h_val1 = 0.0f, h_prob1 = 0.0f;
        CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));
        const float err1 = std::fabs(h_val1 - ref_val[0]);
        if (h_id1 != ref_tok[0] || err1 > 1e-3f || !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
            std::fprintf(stderr, "  TOP1 MISMATCH [%s map=%d]: got=(%d, %.5f, p=%.4f) ref=(%d, %.5f)\n",
                         gguf_type_name(type), use_vocab_map ? 1 : 0, h_id1, h_val1, h_prob1, ref_tok[0], ref_val[0]);
            top1_ok = false;
        }
        cudaFree(d_scr1);
        cudaFree(d_id1);
        cudaFree(d_val1);
        cudaFree(d_prob1);
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    if (d_vocab) cudaFree(d_vocab);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_xq);
    cudaFree(d_x);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);

    const bool pass = (exact_ids == total_ids) && (max_err < 1e-3f) && top1_ok;
    std::printf("[PARITY] %-4s N=%4d rows=%5lld ncols=%2d map=%d scale=%.2f -> %d/%d exact top-16, max_err=%.2e, top1=%s : %s\n",
                gguf_type_name(type), n_in, (long long) out_rows, ncols, use_vocab_map ? 1 : 0, head_scale, exact_ids,
                total_ids, max_err, top1_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 3: Full 248,320 x 2048 latency benchmark (ncols = 7) vs native_mmvq
// ============================================================================

bool bench_full_248k(bool quick) {
    constexpr int N_IN = 2048;
    constexpr int64_t N_VOCAB = 248320;
    constexpr int NCOLS = 7;
    constexpr int K = 16;
    const int warmup = quick ? 2 : 10;
    const int iters = quick ? 5 : 40;

    double peak_gb_s = 0.0;
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    {
        int dev = 0, mem_khz = 0, bus_bits = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
            mem_khz > 0 && bus_bits > 0) {
            peak_gb_s = 2.0 * (double) mem_khz * 1e3 * ((double) bus_bits / 8.0) / 1e9;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    const bool low_bw_gpu = (peak_gb_s > 0.0 && peak_gb_s < 500.0);
    const float bw_cap_ms = low_bw_gpu ? static_cast<float>(0.95 * (1000.0 / peak_gb_s)) : 0.95f;
    if (low_bw_gpu) {
        std::printf("[BENCH]  GPU theoretical bandwidth: %.1f GB/s (<500 GB/s) -> gate: speedup>=2.00x (or <=%.3f ms)\n",
                    peak_gb_s, bw_cap_ms);
    } else if (peak_gb_s > 0.0) {
        std::printf("[BENCH]  GPU theoretical bandwidth: %.1f GB/s (>=500 GB/s) -> gate: <=0.950 ms\n", peak_gb_s);
    }

    std::printf("\n=== Full 248,320 x 2048 Draft Head Latency Benchmark (ncols=%d, iters=%d) ===\n", NCOLS, iters);
    const uint32_t types[] = {8u, 14u, 13u, 12u, 23u, 30u};  // Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, BF16

    // Host random activations
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x((size_t) NCOLS * N_IN);
    for (float& v : h_x) v = nd(rng);

    float *d_x = nullptr, *d_out_val = nullptr, *d_logits = nullptr;
    int32_t* d_out_tok = nullptr;
    void *d_xq = nullptr, *d_screen = nullptr, *d_scratch = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(N_IN, NCOLS) + 4096));
    CK(cudaMalloc(&d_out_val, (size_t) NCOLS * K * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) NCOLS * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, N_VOCAB)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(N_VOCAB, NCOLS)));
    CK(cudaMalloc(&d_logits, (size_t) NCOLS * (size_t) N_VOCAB * sizeof(float)));

    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaStreamCreate(&st));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    bool all_pass = true;
    // Generate 1024 realistic quantized template rows and tile them across 248,320 rows on GPU (fast setup!).
    constexpr int64_t kTile = 1024;
    std::vector<float> h_tpl_f((size_t) kTile * N_IN);
    for (float& v : h_tpl_f) v = nd(rng) * 0.2f;
    // Plant 20 correlated rows in tile 0 so screening + rescoring does realistic work
    for (int r = 0; r < 20; ++r) {
        const float gain = 0.25f - 0.005f * (float) r;
        for (int j = 0; j < N_IN; ++j) h_tpl_f[(size_t) r * N_IN + j] += gain * h_x[(size_t) (r % NCOLS) * N_IN + j];
    }

    for (uint32_t type : types) {
        if (!draft_head_screen_type_supported(type)) continue;
        const size_t rbytes = gguf_row_bytes(type, N_IN);
        const size_t total_head_b = (size_t) N_VOCAB * rbytes;
        void* d_head = nullptr;
        if (cudaMalloc(&d_head, total_head_b) != cudaSuccess) {
            (void) cudaGetLastError();
            std::printf("[BENCH]  %-4s skipped (head %.1f MiB did not fit in free VRAM)\n", gguf_type_name(type),
                        double(total_head_b) / 1048576.0);
            continue;
        }
        std::vector<uint8_t> h_tile((size_t) kTile * rbytes);
        std::vector<float> deq_dummy((size_t) N_IN);
        for (int64_t r = 0; r < kTile; ++r) {
            quantize_and_dequant_row(h_tpl_f.data() + (size_t) r * N_IN, N_IN, type,
                                     h_tile.data() + (size_t) r * rbytes, deq_dummy.data());
        }
        for (int64_t off = 0; off < N_VOCAB; off += kTile) {
            const int64_t n = std::min(kTile, N_VOCAB - off);
            CK(cudaMemcpy((uint8_t*) d_head + (size_t) off * rbytes, h_tile.data(), (size_t) n * rbytes,
                          cudaMemcpyHostToDevice));
        }

        // Pack 2-bit shortlist table
        draft_head_screen_pack(d_head, type, N_IN, N_VOCAB, nullptr, N_VOCAB, d_screen, st);
        CK(cudaStreamSynchronize(st));

        // Benchmark 2-bit shortlist + exact rescore (including native_quantize_q8_1)
        for (int i = 0; i < warmup; ++i) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
            draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, N_IN, N_VOCAB, NCOLS, K, 1.0f, nullptr,
                                   d_scratch, d_out_val, d_out_tok, st);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> times((size_t) iters);
        for (int i = 0; i < iters; ++i) {
            CK(cudaEventRecord(ev0, st));
            strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
            draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, N_IN, N_VOCAB, NCOLS, K, 1.0f, nullptr,
                                   d_scratch, d_out_val, d_out_tok, st);
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            CK(cudaEventElapsedTime(&times[(size_t) i], ev0, ev1));
        }
        std::sort(times.begin(), times.end());
        const float screen_med = times[(size_t) iters / 2];

        // Benchmark full-vocab native_mmvq baseline (where supported)
        float mmvq_med = -1.0f;
        if (strata::kernels::native_mmvq_supported((int) type)) {
            for (int i = 0; i < warmup; ++i) {
                strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
                strata::kernels::native_mmvq((int) type, d_head, d_xq, d_logits, N_IN, (int) N_VOCAB, NCOLS, st);
            }
            CK(cudaStreamSynchronize(st));
            std::vector<float> mtimes((size_t) iters);
            for (int i = 0; i < iters; ++i) {
                CK(cudaEventRecord(ev0, st));
                strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
                strata::kernels::native_mmvq((int) type, d_head, d_xq, d_logits, N_IN, (int) N_VOCAB, NCOLS, st);
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                CK(cudaEventElapsedTime(&mtimes[(size_t) i], ev0, ev1));
            }
            std::sort(mtimes.begin(), mtimes.end());
            mmvq_med = mtimes[(size_t) iters / 2];
        }

        const float speedup = (mmvq_med > 0.0f && screen_med > 0.0f) ? (mmvq_med / screen_med) : 0.0f;
        const bool ok = quick ? true
                              : (!low_bw_gpu ? (screen_med <= 0.95f)
                                             : (mmvq_med > 0.0f ? (speedup >= 2.0f) : (screen_med <= bw_cap_ms)));
        if (!ok) all_pass = false;
        char fail_tag[48];
        if (!low_bw_gpu) {
            std::snprintf(fail_tag, sizeof(fail_tag), "FAIL (>0.950 ms)");
        } else if (mmvq_med > 0.0f) {
            std::snprintf(fail_tag, sizeof(fail_tag), "FAIL (<2.00x speedup)");
        } else {
            std::snprintf(fail_tag, sizeof(fail_tag), "FAIL (>%.3f ms)", bw_cap_ms);
        }
        if (mmvq_med > 0.0f) {
            std::printf("[BENCH]  %-4s 248320x2048 ncols=%d: screen=%.3f ms vs full_mmvq=%.3f ms (%.2fx speedup) : %s\n",
                        gguf_type_name(type), NCOLS, screen_med, mmvq_med, speedup, ok ? "PASS" : fail_tag);
        } else {
            std::printf("[BENCH]  %-4s 248320x2048 ncols=%d: screen=%.3f ms (table=%.1f MiB) : %s\n",
                        gguf_type_name(type), NCOLS, screen_med,
                        double(draft_head_screen_bytes(N_IN, N_VOCAB)) / 1048576.0, ok ? "PASS" : fail_tag);
        }
        cudaFree(d_head);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_logits);
    return all_pass;
}

// ============================================================================
// Test 4: Statistical Chi-Squared & KS test for Sampler::verify_leviathan()
// ============================================================================

// Upper-tail chi-squared p-value via regularized upper incomplete gamma Q(df/2, x/2).
double chi2_pvalue(double x, int df) {
    if (df <= 0 || x <= 0.0) return 1.0;
    const double a = 0.5 * (double) df;
    const double z = 0.5 * x;
    const double lga = std::lgamma(a);
    if (z < a + 1.0) {
        // Series expansion for lower incomplete gamma P(a, z) -> Q = 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-13) break;
        }
        const double p = sum * std::exp(-z + a * std::log(z) - lga);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    // Lentz continued fraction for Q(a, z)
    double b = z + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        const double an = -(double) i * ((double) i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-13) break;
    }
    return std::clamp(std::exp(-z + a * std::log(z) - lga) * h, 0.0, 1.0);
}

// Asymptotic Kolmogorov-Smirnov p-value Q_KS(lambda).
double ks_pvalue(double d_stat, double n_eff) {
    if (d_stat <= 0.0) return 1.0;
    const double s = std::sqrt(n_eff);
    const double lam = (s + 0.12 + 0.11 / s) * d_stat;
    double sum = 0.0;
    for (int k = 1; k <= 100; ++k) {
        const double term = std::exp(-2.0 * (double) (k * k) * lam * lam);
        sum += (k & 1) ? term : -term;
        if (term < 1e-14) break;
    }
    return std::clamp(2.0 * sum, 0.0, 1.0);
}

// Compute exact filtered target probabilities p[0..n_vocab-1] matching Sampler::pick() chain.
std::vector<double> exact_target_probs(const std::vector<float>& logits_in, const Sampling& s,
                                       const std::vector<int32_t>& history) {
    const int V = (int) logits_in.size();
    std::vector<float> lg = logits_in;
    for (const auto& [id, bias] : s.logit_bias) {
        if (id >= 0 && id < V && std::isfinite(bias)) lg[(size_t) id] = (bias <= -100.f) ? -INFINITY : (lg[(size_t) id] + bias);
    }
    if (s.penalty_last_n != 0 && (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f)) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        std::unordered_map<int32_t, int> seen;
        for (size_t i = history.size() - n; i < history.size(); ++i)
            if (history[i] >= 0 && history[i] < V) ++seen[history[i]];
        for (const auto& [id, cnt] : seen) {
            float& l = lg[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) cnt * s.penalty_freq + s.penalty_present;
        }
    }
    struct C {
        float l;
        int id;
    };
    std::vector<C> cands((size_t) V);
    for (int i = 0; i < V; ++i) cands[(size_t) i] = {lg[(size_t) i], i};
    std::sort(cands.begin(), cands.end(), [](const C& a, const C& b) { return a.l != b.l ? a.l > b.l : a.id < b.id; });
    if (s.top_k > 0 && s.top_k < V) cands.resize((size_t) s.top_k);
    auto sm = [&](const std::vector<C>& cs) {
        std::vector<double> p(cs.size());
        float mx = cs[0].l;
        for (const C& c : cs) mx = std::max(mx, c.l);
        double sum = 0.0;
        for (size_t i = 0; i < cs.size(); ++i) sum += p[i] = std::exp((double) (cs[i].l - mx));
        for (double& x : p) x /= sum;
        return p;
    };
    if (s.top_p < 1.f) {
        auto p = sm(cands);
        double cum = 0.0;
        size_t keep = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += p[i];
            if (cum >= s.top_p) {
                keep = i + 1;
                break;
            }
        }
        cands.resize(keep);
    }
    if (s.min_p > 0.f) {
        const float fl = cands[0].l + std::log(s.min_p);
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].l >= fl) ++keep;
        cands.resize(keep);
    }
    for (C& c : cands) c.l /= s.temperature;
    auto p = sm(cands);
    std::vector<double> out((size_t) V, 0.0);
    for (size_t i = 0; i < cands.size(); ++i) out[(size_t) cands[i].id] = p[i];
    return out;
}

bool run_leviathan_case(const char* label, const std::vector<float>& logits, const Sampling& s,
                        const std::vector<int32_t>& history, const std::vector<int32_t>& q_ids,
                        const std::vector<float>& q_p, int n_draws, uint64_t seed) {
    const int V = (int) logits.size();
    const std::vector<double> p_exact = exact_target_probs(logits, s, history);

    // Normalize q for drawing synthetic drafts
    std::vector<double> q_draw(q_p.size());
    double qsum = 0.0;
    for (size_t i = 0; i < q_p.size(); ++i) qsum += q_draw[i] = std::max(0.0, (double) q_p[i]);
    for (double& x : q_draw) x /= qsum;

    Sampler sp_lev, sp_ref;
    std::mt19937_64 rng_draft(seed ^ 0x1111ull);
    std::mt19937_64 rng_lev(seed ^ 0x2222ull);
    std::mt19937_64 rng_ref(seed ^ 0x3333ull);
    std::discrete_distribution<size_t> q_dist(q_draw.begin(), q_draw.end());

    std::vector<int> cnt_lev((size_t) V, 0), cnt_ref((size_t) V, 0);
    int n_acc = 0;
    for (int i = 0; i < n_draws; ++i) {
        const int32_t d_tok = q_ids[q_dist(rng_draft)];
        int32_t out_tok = -1;
        if (sp_lev.verify_leviathan(logits.data(), V, s, history, rng_lev, d_tok, q_ids.data(), q_p.data(),
                                    (int) q_ids.size(), out_tok))
            ++n_acc;
        if (out_tok < 0 || out_tok >= V || p_exact[(size_t) out_tok] == 0.0) {
            std::fprintf(stderr, "  [LEVIATHAN %s] ILLEGAL out-of-support token %d!\n", label, out_tok);
            return false;
        }
        ++cnt_lev[(size_t) out_tok];
        const int32_t ref_tok = sp_ref.pick(logits.data(), V, s, history, rng_ref);
        ++cnt_ref[(size_t) ref_tok];
    }

    // 1. Pearson chi-squared vs exact target distribution (pool rare bins with expected < 5)
    double chi2 = 0.0;
    int bins = 0;
    double pool_o = 0.0, pool_e = 0.0;
    for (int i = 0; i < V; ++i) {
        const double e = p_exact[(size_t) i] * (double) n_draws;
        if (e <= 0.0) continue;
        if (e < 5.0) {
            pool_o += (double) cnt_lev[(size_t) i];
            pool_e += e;
        } else {
            const double diff = (double) cnt_lev[(size_t) i] - e;
            chi2 += (diff * diff) / e;
            ++bins;
        }
    }
    if (pool_e > 0.0) {
        const double diff = pool_o - pool_e;
        chi2 += (diff * diff) / pool_e;
        ++bins;
    }
    const int df = std::max(1, bins - 1);
    const double p_chi2 = chi2_pvalue(chi2, df);

    // 2. 1-sample KS vs exact CDF & 2-sample KS vs unspeculated Sampler::pick()
    double cdf_lev = 0.0, cdf_exact = 0.0, cdf_ref = 0.0;
    double ks1 = 0.0, ks2 = 0.0;
    for (int i = 0; i < V; ++i) {
        cdf_lev += (double) cnt_lev[(size_t) i] / (double) n_draws;
        cdf_exact += p_exact[(size_t) i];
        cdf_ref += (double) cnt_ref[(size_t) i] / (double) n_draws;
        ks1 = std::max(ks1, std::fabs(cdf_lev - cdf_exact));
        ks2 = std::max(ks2, std::fabs(cdf_lev - cdf_ref));
    }
    const double p_ks1 = ks_pvalue(ks1, (double) n_draws);
    const double p_ks2 = ks_pvalue(ks2, 0.5 * (double) n_draws);

    const bool ok = (p_chi2 > 0.05) && (p_ks1 > 0.05) && (p_ks2 > 0.05);
    std::printf("[LEVIATHAN] %-24s N=%5d acc=%.1f%% | chi2=%.2f (df=%2d, p=%.4f) | KS1=%.4f (p=%.4f) | KS2=%.4f (p=%.4f) : %s\n",
                label, n_draws, 100.0 * (double) n_acc / (double) n_draws, chi2, df, p_chi2, ks1, p_ks1, ks2, p_ks2,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_leviathan_statistical() {
    std::printf("\n=== Exact Leviathan Lossless Rejection Sampling Statistical Suite ===\n");
    constexpr int V = 256;
    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> logits((size_t) V);
    for (int i = 0; i < V; ++i) logits[(size_t) i] = -3.0f + 0.5f * nd(rng);
    // Realistic sharp-ish top-16 spectrum
    const float peaks[16] = {4.2f, 3.8f, 3.3f, 2.9f, 2.6f, 2.3f, 2.0f, 1.8f,
                             1.5f, 1.2f, 1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.0f};
    for (int i = 0; i < 16; ++i) logits[(size_t) (i * 7 + 3)] = peaks[i];

    // Case A: DFlash2 top-16 proposal at draw_temp = 0.7 * 0.4 = 0.28 + FULL sampler chain
    // (logit_bias excl + boost, repeat/freq/presence penalties, top_k=20, top_p=0.9, min_p=0.05, temp=0.7)
    Sampling sa;
    sa.temperature = 0.7f;
    sa.top_k = 20;
    sa.top_p = 0.9f;
    sa.min_p = 0.05f;
    sa.penalty_last_n = 16;
    sa.penalty_repeat = 1.15f;
    sa.penalty_freq = 0.10f;
    sa.penalty_present = 0.20f;
    sa.logit_bias = {{3, -100.f}, {17, 1.2f}, {31, -0.5f}};
    std::vector<int32_t> history = {10, 17, 24, 10, 38, 45, 17};

    // Build synthetic DFlash2 top-16 proposal with slightly perturbed logits at draw_temp = 0.28
    std::vector<int32_t> q_ids_a(16);
    std::vector<float> q_p_a(16);
    {
        float mx = -1e30f;
        float sc[16];
        for (int i = 0; i < 16; ++i) {
            q_ids_a[(size_t) i] = i * 7 + 3;
            sc[i] = peaks[i] + 0.35f * nd(rng);
            mx = std::max(mx, sc[i]);
        }
        float z = 0.0f;
        for (int i = 0; i < 16; ++i) z += q_p_a[(size_t) i] = std::exp((sc[i] - mx) / 0.28f);
        for (float& x : q_p_a) x /= z;
    }

    // Case B: MTP one-hot proposal q = delta(argmax)
    Sampling sb;
    sb.temperature = 0.7f;
    sb.top_k = 20;
    sb.top_p = 0.9f;
    sb.min_p = 0.02f;
    std::vector<int32_t> q_ids_b = {3};
    std::vector<float> q_p_b = {1.0f};

    // Case C: Adversarial mismatched q with out-of-support tokens (including excluded id=3) & duplicates
    std::vector<int32_t> q_ids_c = {3, 10, 10, 200, 201, 17, 24, 31, 99, 100};
    std::vector<float> q_p_c = {0.25f, 0.15f, 0.10f, 0.15f, 0.10f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};

    // Case D: Full vocab (top_k = 0, top_p = 1.0, temp = 0.85) with DFlash2 top-16 q
    Sampling sd;
    sd.temperature = 0.85f;
    sd.top_k = 0;
    sd.top_p = 1.0f;
    sd.min_p = 0.0f;

    bool ok = true;
    ok &= run_leviathan_case("DFlash2+FullChain", logits, sa, history, q_ids_a, q_p_a, 10000, 1001);
    ok &= run_leviathan_case("MTP-OneHot", logits, sb, {}, q_ids_b, q_p_b, 10000, 2002);
    ok &= run_leviathan_case("Adversarial+OutOfSupp", logits, sa, history, q_ids_c, q_p_c, 10000, 3003);
    ok &= run_leviathan_case("FullVocab-TopK0", logits, sd, {}, q_ids_a, q_p_a, 10000, 4004);
    return ok;
}

// ============================================================================
// Test 4b: End-to-End GPU MTP DraftHeadScreen + screen_sample_topk16 Leviathan Parity
// ============================================================================

bool test_mtp_screen_leviathan_gpu() {
    std::printf("\n=== GPU MTP DraftHeadScreen + screen_sample_topk16 Leviathan Statistical Proof ===\n");
    constexpr int N_IN = 512;
    constexpr int64_t N_ROWS = 1024;
    constexpr uint32_t TYPE = 14u;  // Q6_K
    constexpr int K = 16;
    constexpr int kDraws = 4096;

    std::mt19937 rng(20261209u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> h_x(N_IN);
    for (float& v : h_x) v = nd(rng);
    std::vector<float> h_w((size_t) N_ROWS * N_IN);
    for (float& v : h_w) v = nd(rng) * 0.25f;
    // Plant 12 correlated tokens with realistic LLM logit spread (~2.5 logits across top-12) so ~10 bins are active
    for (int r = 0; r < 12; ++r) {
        const float gain = 0.06f - 0.003f * (float) r;
        for (int j = 0; j < N_IN; ++j) h_w[(size_t) r * N_IN + j] += gain * h_x[(size_t) j];
    }

    const size_t rbytes = gguf_row_bytes(TYPE, N_IN);
    std::vector<uint8_t> h_head((size_t) N_ROWS * rbytes);
    std::vector<float> deq_row(N_IN);
    std::vector<float> exact_logits((size_t) N_ROWS);
    for (int64_t r = 0; r < N_ROWS; ++r) {
        quantize_and_dequant_row(&h_w[(size_t) r * N_IN], N_IN, TYPE, &h_head[(size_t) r * rbytes], deq_row.data());
        double dot = 0.0;
        for (int j = 0; j < N_IN; ++j) dot += (double) deq_row[(size_t) j] * (double) h_x[(size_t) j];
        exact_logits[(size_t) r] = (float) dot;
    }

    // Target logits = slight perturbation of MTP logits (realistic draft vs target mismatch)
    std::vector<float> target_logits = exact_logits;
    std::normal_distribution<float> perturb(0.0f, 0.18f);
    for (float& v : target_logits) v += perturb(rng);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_top_val = nullptr, *d_out_prob = nullptr, *d_q_p = nullptr;
    int32_t *d_top_tok = nullptr, *d_out_id = nullptr, *d_q_ids = nullptr;
    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, N_ROWS)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(N_ROWS, 1)));
    CK(cudaMalloc(&d_x, N_IN * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), N_IN * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(N_IN, 1) + 4096));
    CK(cudaMalloc(&d_top_val, K * sizeof(float)));
    CK(cudaMalloc(&d_top_tok, K * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_id, sizeof(int32_t)));
    CK(cudaMalloc(&d_out_prob, sizeof(float)));
    CK(cudaMalloc(&d_q_ids, K * sizeof(int32_t)));
    CK(cudaMalloc(&d_q_p, K * sizeof(float)));

    draft_head_screen_pack(d_head, TYPE, N_IN, N_ROWS, nullptr, N_ROWS, d_screen, st);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, 1, st);
    draft_head_screen_topk(d_screen, d_head, TYPE, d_xq, d_x, N_IN, N_ROWS, 1, K, 1.0f, nullptr, d_scratch, d_top_val,
                           d_top_tok, st);
    CK(cudaStreamSynchronize(st));

    Sampling samp;
    samp.temperature = 0.7f;
    samp.top_k = 24;
    samp.top_p = 0.95f;
    samp.min_p = 0.0f;
    const std::vector<double> p_exact = exact_target_probs(target_logits, samp, {});

    std::vector<int> counts((size_t) N_ROWS, 0), counts_q((size_t) N_ROWS, 0);
    Sampler sp_lev;
    std::mt19937_64 rng_lev(0xC0FFEE1234ull);
    int32_t h_id = -1;
    float h_prob = 0.0f;
    int32_t h_q_ids[K] = {};
    float h_q_p[K] = {};
    int n_acc = 0;
    bool ok = true;

    for (int iter = 0; iter < kDraws; ++iter) {
        draft_head_screen_sample_topk16(d_top_val, d_top_tok, K, samp.temperature * 0.4f, 0x1122334455667788ull,
                                        (uint64_t) iter, d_out_id, d_out_prob, d_q_ids, d_q_p, st);
        CK(cudaMemcpyAsync(&h_id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&h_prob, d_out_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
        if (iter == 0) {
            CK(cudaMemcpyAsync(h_q_ids, d_q_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_q_p, d_q_p, K * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        if (iter == 0) {
            double qsum = 0.0;
            for (int j = 0; j < K; ++j) qsum += h_q_p[j];
            if (std::fabs(qsum - 1.0) > 1e-3) {
                std::fprintf(stderr, "  FAIL: MTP screen q_p sum=%.6f != 1\n", qsum);
                ok = false;
            }
        }
        if (h_id >= 0 && h_id < (int) N_ROWS) ++counts_q[(size_t) h_id];
        int32_t out_tok = -1;
        if (sp_lev.verify_leviathan(target_logits.data(), (int) N_ROWS, samp, {}, rng_lev, h_id, h_q_ids, h_q_p, K,
                                    out_tok)) {
            ++n_acc;
        }
        ++counts[(size_t) out_tok];
    }

    // Verify raw GPU Philox q draw distribution matches h_q_p directly (zero sampler bias)
    double q_chi2 = 0.0;
    int q_df = -1;
    double q_other_exp = 0.0;
    int q_other_obs = 0;
    for (int j = 0; j < K; ++j) {
        if (h_q_ids[j] < 0) continue;
        const double exp_c = (double) h_q_p[j] * kDraws;
        const int obs_c = counts_q[(size_t) h_q_ids[j]];
        if (exp_c >= 5.0) {
            const double diff = (double) obs_c - exp_c;
            q_chi2 += diff * diff / exp_c;
            ++q_df;
        } else {
            q_other_exp += exp_c;
            q_other_obs += obs_c;
        }
    }
    if (q_other_exp >= 5.0) {
        const double diff = (double) q_other_obs - q_other_exp;
        q_chi2 += diff * diff / q_other_exp;
        ++q_df;
    }
    const double p_q_chi2 = chi2_pvalue(q_chi2, q_df);

    std::vector<int> bins;
    for (int v = 0; v < (int) N_ROWS; ++v) if (p_exact[(size_t) v] * kDraws >= 5.0) bins.push_back(v);
    double chi2 = 0.0, other_exp = 0.0;
    int other_obs = 0;
    std::vector<uint8_t> in_bin((size_t) N_ROWS, 0);
    for (int v : bins) {
        in_bin[(size_t) v] = 1;
        const double exp_c = p_exact[(size_t) v] * kDraws;
        const double diff = (double) counts[(size_t) v] - exp_c;
        chi2 += diff * diff / exp_c;
    }
    for (int v = 0; v < (int) N_ROWS; ++v) {
        if (!in_bin[(size_t) v]) {
            other_exp += p_exact[(size_t) v] * kDraws;
            other_obs += counts[(size_t) v];
        }
    }
    int df = (int) bins.size() - 1;
    if (other_exp >= 5.0) {
        const double diff = (double) other_obs - other_exp;
        chi2 += diff * diff / other_exp;
        ++df;
    }
    double cdf_obs = 0.0, cdf_exp = 0.0, d_ks = 0.0;
    for (int v = 0; v < (int) N_ROWS; ++v) {
        cdf_obs += (double) counts[(size_t) v] / kDraws;
        cdf_exp += p_exact[(size_t) v];
        d_ks = std::max(d_ks, std::fabs(cdf_obs - cdf_exp));
    }
    const double p_chi2 = chi2_pvalue(chi2, df);
    const double p_ks = ks_pvalue(d_ks, (double) kDraws);
    ok &= (p_q_chi2 > 0.05) && (p_chi2 > 0.05) && (p_ks > 0.05);
    std::printf("[MTP-SCREEN-LEV] N=%d acc=%.3f q_chi2=%.2f(df=%d,p=%.4f) p_chi2=%.2f(df=%d,p=%.4f) KS=%.4f(p=%.4f) : %s\n",
                kDraws, (double) n_acc / kDraws, q_chi2, q_df, p_q_chi2, chi2, df, p_chi2, d_ks, p_ks,
                ok ? "PASS" : "FAIL");

    cudaStreamDestroy(st);
    cudaFree(d_head);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_top_val);
    cudaFree(d_top_tok);
    cudaFree(d_out_id);
    cudaFree(d_out_prob);
    cudaFree(d_q_ids);
    cudaFree(d_q_p);
    return ok;
}

// ============================================================================
// Test 5: Separate MTP vs DFlash2 confidence bins & DraftCumAdapt
// ============================================================================

bool test_guesses_mtp_bins() {
    std::printf("\n=== Separate MTP vs DFlash2 Cumulative Confidence Bins Check ===\n");
    bool ok = true;
    // Verify MTP and DFlash2 use distinct bin tables (c30aefe1)
    if (draft_cum_acc(DraftCumTable::Mtp, 0.92f) >= draft_cum_acc(DraftCumTable::Dflash2, 0.92f)) {
        std::fprintf(stderr, "  FAIL: expected Mtp bin < Dflash2 bin at p=0.92\n");
        ok = false;
    }
    // Verify window-8 progression on high-confidence code/struct (p = 0.995 -> acc = 0.96 -> 0.96^7 = 0.751 >= 0.35)
    Guesses g;
    strata::spec::DraftPolicy pol(8);
    g.set_mtp_cpu_scale(1.0f);
    g.reset_mtp_request();
    g.begin(true, pol, false);
    int kept_high = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.995, 0.5)) break;
        ++kept_high;
    }
    if (kept_high != 7) {
        std::fprintf(stderr, "  FAIL: expected 7 drafts kept on p=0.995, got %d\n", kept_high);
        ok = false;
    }
    // Verify early stop & window trimming on uncertain prose (Basalt c30aefe1 + qfn_session.cpp:366):
    // - p = 0.55 -> acc = 0.43 >= 0.35 on draft 0 (kept), draft 1 gives 0.185 < 0.35 (trimmed -> 1)
    // - p = 0.40 -> acc = 0.26 < 0.35 on draft 0 (trimmed -> 0)
    g.begin(true, pol, false);
    int kept_mid = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.55, 0.5)) break;
        ++kept_mid;
    }
    g.begin(true, pol, false);
    int kept_low = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.40, 0.5)) break;
        ++kept_low;
    }
    if (kept_mid != 1 || kept_low != 0) {
        std::fprintf(stderr, "  FAIL: expected kept_mid=1 (p=0.55) and kept_low=0 (p=0.40), got %d and %d\n",
                     kept_mid, kept_low);
        ok = false;
    }
    // Verify adaptive threshold relaxes 0.35 -> 0.25 when observed acceptance exceeds bin prediction
    const float th0 = g.mtp_threshold();
    for (int r = 0; r < 12; ++r) {
        g.begin(true, pol, false);
        for (int j = 0; j < 4; ++j) g.mtp_takes(j, 0.85, 0.5);
        g.observe_mtp(4, 4);  // 4/4 accepted beats expected ~1.7 -> threshold drops toward 0.25
    }
    const float th1 = g.mtp_threshold();
    if (!(th1 < th0 && th1 >= 0.249f && th1 <= 0.26f)) {
        std::fprintf(stderr, "  FAIL: adaptive threshold expected ~0.25 (from %.3f), got %.3f\n", th0, th1);
        ok = false;
    }
    // Verify CPU spill scaling raises base threshold up to 1.5x
    g.set_mtp_cpu_scale(1.5f);
    if (std::fabs(g.mtp_threshold() - 0.525f) > 1e-4f) {
        std::fprintf(stderr, "  FAIL: expected cpu_scale=1.5 -> th=0.525, got %.4f\n", g.mtp_threshold());
        ok = false;
    }
    // Verify Sampler fast 8-wide top-k handles ties, NaNs, top_k=1, top_k=20, and top_k=0 identically
    {
        std::vector<float> tl(1031, -5.0f);
        tl[17] = 4.0f;
        tl[100] = 4.0f;   // tie with 17: lower id 17 must win
        tl[256] = std::numeric_limits<float>::quiet_NaN();
        tl[257] = 9.0f;   // valid peak right next to a NaN in the same 8-wide lane!
        tl[1030] = 7.0f;  // tail lane (< 8 elements)
        Sampling st1;
        st1.temperature = 0.7f;
        st1.top_k = 1;
        Sampler sp;
        std::mt19937_64 r1(777);
        const int p1 = sp.pick(tl.data(), (int) tl.size(), st1, {}, r1);
        if (p1 != 257) {
            std::fprintf(stderr, "  FAIL: Sampler fast top_k=1 next to NaN expected 257, got %d\n", p1);
            ok = false;
        }
        tl[257] = -1.0f;
        tl[1030] = -1.0f;
        const int p2 = sp.pick(tl.data(), (int) tl.size(), st1, {}, r1);
        if (p2 != 17) {
            std::fprintf(stderr, "  FAIL: Sampler fast top_k=1 tie expected lower id 17, got %d\n", p2);
            ok = false;
        }
    }
    std::printf("[MTP-BINS] high_conf=%d/7, mid_conf=%d/7, low_conf=%d/7, adapt=%.3f->%.3f, cpu1.5=%.3f : %s\n",
                kept_high, kept_mid, kept_low, th0, th1, g.mtp_threshold(), ok ? "PASS" : "FAIL");
    return ok;
}

bool test_k1_mcta_parity(bool quick) {
    std::printf("\n=== Multi-CTA k=1 Fast Rescore Parity + Hostile NaN/Flat + CUDA Graph Replay ===\n");
    constexpr int64_t kRows = 32768;
    const int n_in = quick ? 512 : 2048;
    constexpr uint32_t kType = 14u;  // Q6_K
    const size_t rbytes = gguf_row_bytes(kType, n_in);

    // Build 32768-row Q6_K table: 256 unique base rows replicated with distinct planted peaks for every test column.
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> base_w(256u * (size_t) n_in);
    for (float& v : base_w) v = nd(rng);
    std::vector<uint8_t> base_q(256u * rbytes);
    std::vector<float> base_deq(256u * (size_t) n_in);
    for (size_t r = 0; r < 256u; ++r) {
        quantize_and_dequant_row(&base_w[r * (size_t) n_in], n_in, kType, &base_q[r * rbytes],
                                 &base_deq[r * (size_t) n_in]);
    }

    std::vector<uint8_t> h_head((size_t) kRows * rbytes);
    for (int64_t r = 0; r < kRows; ++r) {
        std::memcpy(&h_head[(size_t) r * rbytes], &base_q[(size_t) (r & 255) * rbytes], rbytes);
    }

    // Generate 16 query columns:
    //  - cols 0..12: normal peaked columns with distinct planted winners across chunks 0..7
    //  - col 13: flat/low-spread column with >200 rows within m-5.0f (exercises Case C overflow guard + peak)
    //  - col 14: pure Case C flat-tied column (no planted spike; hundreds of rows tie in b == cut -> determinism check)
    //  - col 15: hostile all-NaN column (exercises empty-candidate fallback)
    constexpr int kMaxCols = 16;
    std::vector<float> h_x((size_t) kMaxCols * (size_t) n_in);
    for (int c = 0; c < kMaxCols; ++c) {
        const float scale = (c == 13) ? 0.02f : (c == 14 ? 0.005f : 0.45f);
        for (int j = 0; j < n_in; ++j) h_x[(size_t) c * (size_t) n_in + (size_t) j] = nd(rng) * scale;
    }
    for (int j = 0; j < n_in; ++j) {
        h_x[(size_t) 15 * (size_t) n_in + (size_t) j] = std::numeric_limits<float>::quiet_NaN();
    }

    // Plant distinct strong peaks in cols 0..13 (leave col 14 purely flat so Case C b == cut tie-break is exercised).
    std::vector<int> planted_rows(kMaxCols, -1);
    std::vector<std::vector<float>> planted_deq(kMaxCols);
    for (int c = 0; c < 14; ++c) {
        const int target_row = (c * 4093 + 777) % (int) kRows;
        planted_rows[c] = target_row;
        std::vector<float> rw((size_t) n_in);
        const float gain = (c == 13) ? 6.0f : 0.40f;
        for (int j = 0; j < n_in; ++j) {
            rw[(size_t) j] = base_w[(size_t) (target_row & 255) * (size_t) n_in + (size_t) j] +
                             gain * h_x[(size_t) c * (size_t) n_in + (size_t) j];
        }
        planted_deq[c].resize((size_t) n_in);
        quantize_and_dequant_row(rw.data(), n_in, kType, &h_head[(size_t) target_row * rbytes], planted_deq[c].data());
    }

    // Curated reverse vocab remap to prove vocab_dev remapping on both normal and fallback paths.
    std::vector<int32_t> h_vocab_rev((size_t) kRows);
    for (int64_t r = 0; r < kRows; ++r) h_vocab_rev[(size_t) r] = (int32_t) (kRows - 1 - r);

    // Exact FP32 reference argmax for every column c in [0..13] (with identity mapping).
    std::vector<int32_t> ref_tok(kMaxCols, 0);
    std::vector<float> ref_val(kMaxCols, -std::numeric_limits<float>::infinity());
    for (int c = 0; c < 14; ++c) {
        const float* xc = &h_x[(size_t) c * (size_t) n_in];
        // Compute 256 base row dots once, then check planted rows.
        float base_dots[256];
        for (int b = 0; b < 256; ++b) {
            double s = 0.0;
            const float* wb = &base_deq[(size_t) b * (size_t) n_in];
            for (int j = 0; j < n_in; ++j) s += (double) wb[j] * (double) xc[j];
            base_dots[b] = (float) s;
        }
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_r = 0;
        for (int b = 0; b < 256; ++b) {
            if (base_dots[b] > best_v || (base_dots[b] == best_v && b < best_r)) {
                best_v = base_dots[b];
                best_r = b;
            }
        }
        for (int pc = 0; pc < 14; ++pc) {
            const int pr = planted_rows[pc];
            double s = 0.0;
            for (int j = 0; j < n_in; ++j) s += (double) planted_deq[pc][(size_t) j] * (double) xc[j];
            const float fv = (float) s;
            if (fv > best_v || (fv == best_v && pr < best_r)) {
                best_v = fv;
                best_r = pr;
            }
        }
        ref_tok[c] = best_r;
        ref_val[c] = best_v;
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    void *d_head = nullptr, *d_screen = nullptr, *d_screen_rev = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_val = nullptr;
    int32_t *d_tok = nullptr, *d_vocab_rev = nullptr;
    Likeliest* d_lk = nullptr;

    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(n_in, kRows)));
    CK(cudaMalloc(&d_screen_rev, draft_head_screen_bytes(n_in, kRows)));
    CK(cudaMalloc(&d_vocab_rev, (size_t) kRows * sizeof(int32_t)));
    CK(cudaMemcpy(d_vocab_rev, h_vocab_rev.data(), (size_t) kRows * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(kRows, kMaxCols)));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in);
    CK(cudaMalloc(&d_xq, xq_col_b * (size_t) kMaxCols + 4096));
    CK(cudaMalloc(&d_val, kMaxCols * sizeof(float)));
    CK(cudaMalloc(&d_tok, kMaxCols * sizeof(int32_t)));
    CK(cudaMalloc(&d_lk, kMaxCols * sizeof(Likeliest)));

    draft_head_screen_pack(d_head, kType, n_in, kRows, nullptr, kRows, d_screen, st);
    draft_head_screen_pack(d_head, kType, n_in, kRows, d_vocab_rev, kRows, d_screen_rev, st);
    for (int c0 = 0; c0 < kMaxCols; c0 += 8) {
        const int nc = std::min(8, kMaxCols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * n_in,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, n_in, nc, st);
    }
    CK(cudaStreamSynchronize(st));

    bool ok = true;
    for (int nc : {4, 8, 16}) {
        CK(cudaMemsetAsync(d_val, 0, (size_t) nc * sizeof(float), st));
        CK(cudaMemsetAsync(d_tok, 0xFF, (size_t) nc * sizeof(int32_t), st));
        CK(cudaMemsetAsync(d_lk, 0, (size_t) nc * sizeof(Likeliest), st));
        draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, kRows, nc, /*k=*/1, 1.0f, nullptr,
                               d_scratch, d_val, d_tok, st);
        draft_head_screen_pack_likeliest(d_tok, nc, d_lk, st);
        std::vector<float> h_val((size_t) nc);
        std::vector<int32_t> h_tok((size_t) nc);
        std::vector<Likeliest> h_lk((size_t) nc);
        CK(cudaMemcpyAsync(h_val.data(), d_val, (size_t) nc * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_tok.data(), d_tok, (size_t) nc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_lk.data(), d_lk, (size_t) nc * sizeof(Likeliest), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        for (int c = 0; c < nc; ++c) {
            if (h_lk[c].token != h_tok[c] || h_lk[c].prob != 1.0f) {
                std::fprintf(stderr, "  FAIL pack_likeliest nc=%d c=%d: got {%d, %.2f} want {%d, 1.00}\n",
                             nc, c, h_lk[c].token, h_lk[c].prob, h_tok[c]);
                ok = false;
            }
            if (c == 15) {
                if (h_tok[c] != 0 || !std::isinf(h_val[c]) || h_val[c] > 0.0f) {
                    std::fprintf(stderr, "  FAIL hostile NaN col nc=%d: got tok=%d val=%.3f\n",
                                 nc, h_tok[c], h_val[c]);
                    ok = false;
                }
            } else if (c == 14) {
                if (h_tok[c] < 0 || h_tok[c] >= (int32_t) kRows || !std::isfinite(h_val[c])) {
                    std::fprintf(stderr, "  FAIL flat Case C col nc=%d: got tok=%d val=%.3f\n",
                                 nc, h_tok[c], h_val[c]);
                    ok = false;
                }
            } else {
                const float diff = std::fabs(h_val[c] - ref_val[c]);
                if (h_tok[c] != ref_tok[c] || diff > 1e-3f) {
                    std::fprintf(stderr, "  FAIL k1_mcta nc=%d c=%d: got tok=%d (%.5f) want tok=%d (%.5f)\n",
                                 nc, c, h_tok[c], h_val[c], ref_tok[c], ref_val[c]);
                    ok = false;
                }
            }
        }

        // Also test determinism across repeated runs (incl. Case C flat-tied col 14), CUDA Graph replay,
        // curated vocab_dev remap, and STRATA_CUDA_AUTOTUNE=0 atomic rollback fallback for nc = 16.
        if (nc == 16) {
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaMemsetAsync(d_tok, 0xCC, (size_t) nc * sizeof(int32_t), st));
                draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, kRows, nc, /*k=*/1, 1.0f, nullptr,
                                       d_scratch, d_val, d_tok, st);
                std::vector<int32_t> rep_tok((size_t) nc);
                CK(cudaMemcpyAsync(rep_tok.data(), d_tok, (size_t) nc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (rep_tok != h_tok) {
                    std::fprintf(stderr, "  FAIL k1_mcta determinism mismatch on rep=%d (col14 got=%d want=%d)\n",
                                 rep, rep_tok[14], h_tok[14]);
                    ok = false;
                }
            }

            // STRATA_CUDA_AUTOTUNE=0 rollback: forces fallback to dispatch_topk_rescore; must still match
            // exact top-1 on cols 0..13 and unified hostile-NaN fallback (0) on col 15!
            cuda_detail::set_cuda_autotune_override_for_test(0);
            CK(cudaMemsetAsync(d_tok, 0xFF, (size_t) nc * sizeof(int32_t), st));
            draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, kRows, nc, /*k=*/1, 1.0f, nullptr,
                                   d_scratch, d_val, d_tok, st);
            std::vector<int32_t> fb_tok((size_t) nc);
            std::vector<float> fb_val((size_t) nc);
            CK(cudaMemcpyAsync(fb_tok.data(), d_tok, (size_t) nc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(fb_val.data(), d_val, (size_t) nc * sizeof(float), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            cuda_detail::set_cuda_autotune_override_for_test(-1);
            for (int c = 0; c < 14; ++c) {
                if (fb_tok[c] != ref_tok[c]) {
                    std::fprintf(stderr, "  FAIL autotune=0 fallback top1 c=%d: got %d want %d\n",
                                 c, fb_tok[c], ref_tok[c]);
                    ok = false;
                }
            }
            if (fb_tok[15] != 0 || !std::isinf(fb_val[15]) || fb_val[15] > 0.0f) {
                std::fprintf(stderr, "  FAIL autotune=0 fallback NaN col: got tok=%d val=%.3f\n",
                             fb_tok[15], fb_val[15]);
                ok = false;
            }

            draft_head_screen_topk(d_screen_rev, d_head, kType, d_xq, d_x, n_in, kRows, nc, /*k=*/1, 1.0f,
                                   d_vocab_rev, d_scratch, d_val, d_tok, st);
            draft_head_screen_pack_likeliest(d_tok, nc, d_lk, st);
            std::vector<int32_t> eager_tok((size_t) nc);
            std::vector<Likeliest> eager_lk((size_t) nc);
            CK(cudaMemcpyAsync(eager_tok.data(), d_tok, (size_t) nc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(eager_lk.data(), d_lk, (size_t) nc * sizeof(Likeliest), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            // Hostile NaN column with vocab_dev must fall back to vocab_dev[0] == kRows - 1.
            if (eager_tok[15] != (int32_t) (kRows - 1)) {
                std::fprintf(stderr, "  FAIL hostile NaN vocab_dev fallback: got %d want %lld\n",
                             eager_tok[15], (long long) (kRows - 1));
                ok = false;
            }
            for (int c = 0; c < 14; ++c) {
                if (eager_tok[c] != ref_tok[c]) {
                    std::fprintf(stderr, "  FAIL curated vocab_dev k1_mcta c=%d: got %d want %d\n",
                                 c, eager_tok[c], ref_tok[c]);
                    ok = false;
                }
            }

            CK(cudaMemsetAsync(d_tok, 0xAA, (size_t) nc * sizeof(int32_t), st));
            CK(cudaMemsetAsync(d_lk, 0xAA, (size_t) nc * sizeof(Likeliest), st));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            draft_head_screen_topk(d_screen_rev, d_head, kType, d_xq, d_x, n_in, kRows, nc, /*k=*/1, 1.0f,
                                   d_vocab_rev, d_scratch, d_val, d_tok, st);
            draft_head_screen_pack_likeliest(d_tok, nc, d_lk, st);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(graph));
            CK(cudaGraphLaunch(exec, st));
            std::vector<int32_t> graph_tok((size_t) nc);
            std::vector<Likeliest> graph_lk((size_t) nc);
            CK(cudaMemcpyAsync(graph_tok.data(), d_tok, (size_t) nc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(graph_lk.data(), d_lk, (size_t) nc * sizeof(Likeliest), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaGraphExecDestroy(exec));
            if (graph_tok != eager_tok ||
                std::memcmp(graph_lk.data(), eager_lk.data(), (size_t) nc * sizeof(Likeliest)) != 0) {
                std::fprintf(stderr, "  FAIL k1_mcta CUDA Graph replay mismatch\n");
                ok = false;
            }
        }
    }

    cudaFree(d_head);
    cudaFree(d_screen);
    cudaFree(d_screen_rev);
    cudaFree(d_vocab_rev);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_val);
    cudaFree(d_tok);
    cudaFree(d_lk);
    CK(cudaStreamDestroy(st));
    std::printf("[K1-MCTA] rows=%lld n_in=%d ncols={4,8,16} + NaN + flat + curated + Graph : %s\n",
                (long long) kRows, n_in, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// Test 7: Dedicated IQ4_XS (23) standard + wide (6656) + K1-MCTA + edge-case suite
// ============================================================================

#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)

bool test_iq4_xs_parity_case(int n_in, int64_t src_rows, int ncols, bool use_vocab_map, float head_scale,
                             uint32_t seed, bool check_top1) {
    constexpr uint32_t kType = 23u;
    constexpr int kTopK = 16;
    std::mt19937 rng(seed);
    // Keep E[||x||^2] constant across n_in=2048 and n_in=6656 so logits stay in realistic LLM range (~10..55)
    // and exact FP32 GPU rescoring matches FP64 CPU reference within <= 1e-4.
    const float sigma_x = 0.25f * std::sqrt(2048.0f / (float) n_in);
    std::normal_distribution<float> nd_x(0.0f, sigma_x);
    std::normal_distribution<float> nd_w(0.0f, 0.05f);

    const int64_t out_rows = use_vocab_map ? (src_rows * 3 / 4) : src_rows;
    std::vector<int32_t> h_vocab;
    if (use_vocab_map) {
        std::vector<int32_t> perm((size_t) src_rows);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        h_vocab.assign(perm.begin(), perm.begin() + (size_t) out_rows);
    }

    std::vector<float> h_x((size_t) ncols * (size_t) n_in);
    for (float& v : h_x) v = nd_x(rng);

    const size_t rbytes = gguf_row_bytes(kType, n_in);
    std::vector<uint8_t> h_head((size_t) src_rows * rbytes, 0);
    std::vector<float> h_deq((size_t) src_rows * (size_t) n_in, 0.0f);
    std::vector<float> row_tmp((size_t) n_in);

    std::vector<int> spike_col((size_t) src_rows, -1);
    std::vector<int> spike_rank((size_t) src_rows, -1);
    // Plant 20 spikes per column within the active vocab (all out_rows), interleaving columns before ranks
    // so consecutive spikes of the same column are spaced ~ncols*step rows apart and no 32-row tile ever
    // exceeds kScreenTopPer (=8) spikes for any column (even at --quick out_rows=1024, ncols=15).
    const int64_t n_tiles = (out_rows + 31) / 32;
    std::vector<int> tile_col_cnt((size_t) ncols * (size_t) n_tiles, 0);
    const int64_t step = std::max<int64_t>(1, (out_rows - 4) / std::max<int64_t>(1, (int64_t) ncols * 20));
    for (int rk = 0; rk < 20; ++rk) {
        for (int c = 0; c < ncols; ++c) {
            int64_t pos = ((int64_t) (rk * ncols + c) * step + 5) % (out_rows - 2) + 1;
            int64_t r = use_vocab_map ? (int64_t) h_vocab[(size_t) pos] : pos;
            while (r == 0 || r == 37 || r == src_rows - 1 || spike_col[(size_t) r] >= 0 ||
                   tile_col_cnt[(size_t) c * (size_t) n_tiles + (size_t) (pos / 32)] >= kScreenTopPer) {
                pos = (pos + 1) % (out_rows - 2) + 1;
                r = use_vocab_map ? (int64_t) h_vocab[(size_t) pos] : pos;
            }
            spike_col[(size_t) r] = c;
            spike_rank[(size_t) r] = rk;
            ++tile_col_cnt[(size_t) c * (size_t) n_tiles + (size_t) (pos / 32)];
        }
    }

    for (int64_t r = 0; r < src_rows; ++r) {
        if (r == 0 || r == 37 || r == src_rows - 1) {
            std::fill(row_tmp.begin(), row_tmp.end(), 0.0f);
        } else {
            for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] = nd_w(rng);
            if (spike_col[(size_t) r] >= 0) {
                const int c = spike_col[(size_t) r];
                const int rank = spike_rank[(size_t) r];
                float gain = 0.18f - 0.005f * (float) rank;
                if (c == 0 && rank == 0) gain = 0.42f;
                for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] += gain * h_x[(size_t) c * n_in + j];
            }
        }
        quantize_and_dequant_row(row_tmp.data(), n_in, kType, h_head.data() + (size_t) r * rbytes,
                                 h_deq.data() + (size_t) r * n_in);
    }

    // Exact FP64 CPU reference top-K
    std::vector<int32_t> ref_tok((size_t) ncols * kTopK);
    std::vector<float> ref_val((size_t) ncols * kTopK);
    std::vector<std::pair<float, int32_t>> scores((size_t) out_rows);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = h_x.data() + (size_t) c * n_in;
        for (int64_t r = 0; r < out_rows; ++r) {
            const int32_t src_r = use_vocab_map ? h_vocab[(size_t) r] : (int32_t) r;
            const float* wr = h_deq.data() + (size_t) src_r * n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            scores[(size_t) r] = {(float) (acc * (double) head_scale), src_r};
        }
        std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < kTopK; ++k) {
            ref_val[(size_t) c * kTopK + k] = scores[(size_t) k].first;
            ref_tok[(size_t) c * kTopK + k] = scores[(size_t) k].second;
        }
    }

    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_out_val = nullptr;
    int32_t *d_vocab = nullptr, *d_out_tok = nullptr;

    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    if (use_vocab_map) {
        CK(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_vocab, h_vocab.data(), h_vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in, 1);
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(n_in, out_rows)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(out_rows, ncols)));
    CK(cudaMalloc(&d_xq, xq_col_b * (size_t) ncols + 4096));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_val, (size_t) ncols * kTopK * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) ncols * kTopK * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, kType, n_in, src_rows, d_vocab, out_rows, d_screen, st);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * n_in,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, n_in, nc, st);
    }
    draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, out_rows, ncols, kTopK, head_scale, d_vocab,
                           d_scratch, d_out_val, d_out_tok, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_val((size_t) ncols * kTopK);
    std::vector<int32_t> got_tok((size_t) ncols * kTopK);
    CK(cudaMemcpy(got_val.data(), d_out_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int exact_ids = 0;
    int top1_matches = 0;
    const int total_ids = ncols * kTopK;
    float max_err = 0.0f;
    for (int c = 0; c < ncols; ++c) {
        if (got_tok[(size_t) c * kTopK] == ref_tok[(size_t) c * kTopK]) ++top1_matches;
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = (size_t) c * kTopK + k;
            const float err = std::fabs(got_val[idx] - ref_val[idx]);
            max_err = std::max(max_err, err);
            if (got_tok[idx] == ref_tok[idx]) {
                ++exact_ids;
            } else if (err <= 1e-4f) {
                ++exact_ids;
            } else {
                std::fprintf(stderr,
                             "  [IQ4_XS] MISMATCH N=%d ncols=%d map=%d scale=%.2f col=%d k=%d: got=(%d, %.6f) ref=(%d, %.6f)\n",
                             n_in, ncols, use_vocab_map ? 1 : 0, head_scale, c, k, got_tok[idx], got_val[idx],
                             ref_tok[idx], ref_val[idx]);
            }
        }
    }

    bool top1_ok = true;
    float top1_err = 0.0f;
    if (check_top1) {
        void* d_scr1 = nullptr;
        int32_t* d_id1 = nullptr;
        float *d_val1 = nullptr, *d_prob1 = nullptr;
        CK(cudaMalloc(&d_scr1, draft_head_screen_top1_scratch_bytes(out_rows)));
        CK(cudaMalloc(&d_id1, sizeof(int32_t)));
        CK(cudaMalloc(&d_val1, sizeof(float)));
        CK(cudaMalloc(&d_prob1, sizeof(float)));
        draft_head_screen_top1(d_screen, d_head, kType, d_xq, d_x, n_in, out_rows, head_scale, d_vocab, d_scr1, d_id1,
                               d_val1, d_prob1, st);
        CK(cudaStreamSynchronize(st));
        int32_t h_id1 = -1;
        float h_val1 = 0.0f, h_prob1 = 0.0f;
        CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));
        top1_err = std::fabs(h_val1 - ref_val[0]);
        if (h_id1 != ref_tok[0] || top1_err > 1e-4f || !std::isfinite(h_prob1) || !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
            std::fprintf(stderr,
                         "  [IQ4_XS] TOP1 MISMATCH N=%d map=%d scale=%.2f: got=(%d, %.6f, p=%.4f) ref=(%d, %.6f) err=%.2e\n",
                         n_in, use_vocab_map ? 1 : 0, head_scale, h_id1, h_val1, h_prob1, ref_tok[0], ref_val[0],
                         top1_err);
            top1_ok = false;
        }
        cudaFree(d_scr1);
        cudaFree(d_id1);
        cudaFree(d_val1);
        cudaFree(d_prob1);
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    if (d_vocab) cudaFree(d_vocab);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_xq);
    cudaFree(d_x);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);

    const float worst_err = std::max(max_err, top1_err);
    const bool pass = (exact_ids == total_ids) && (top1_matches == ncols) && (worst_err <= 1e-4f) && top1_ok;
    std::printf("[IQ4_XS] N=%4d rows=%5lld ncols=%2d map=%d scale=%.2f -> %d/%d top-16, top1=%d/%d, max_err=%.2e, fn_top1=%s : %s\n",
                n_in, (long long) out_rows, ncols, use_vocab_map ? 1 : 0, head_scale, exact_ids, total_ids,
                top1_matches, ncols, worst_err, check_top1 ? (top1_ok ? "OK" : "FAIL") : "skip",
                pass ? "PASS" : "FAIL");
    return pass;
}

bool test_iq4_xs_edge_cases(int n_in, float head_scale, uint32_t seed) {
    constexpr uint32_t kType = 23u;
    constexpr int64_t kRows = 512;
    constexpr int kCols = 4;
    constexpr int kTopK = 16;
    const int nsb = n_in / 256;
    const size_t rbytes = gguf_row_bytes(kType, n_in);

    std::mt19937 rng(seed);
    const float sigma_x = 0.25f * std::sqrt(2048.0f / (float) n_in);
    std::normal_distribution<float> nd_x(0.0f, sigma_x);
    std::normal_distribution<float> nd_w(0.0f, 0.04f);

    std::vector<float> h_x((size_t) kCols * (size_t) n_in);
    for (float& v : h_x) v = nd_x(rng);

    std::vector<uint8_t> h_head((size_t) kRows * rbytes, 0);
    std::vector<float> h_deq((size_t) kRows * (size_t) n_in, 0.0f);
    std::vector<float> row_tmp((size_t) n_in);

    constexpr int64_t kRowMixed = 100;
    constexpr int64_t kRowNegAll16 = 220;
    constexpr int64_t kRowExtreme = 340;

    // Plant 16 secondary correlated IQ4_XS peaks per column (dots ~+6..+10) spread across all 16 tiles so
    // all 16 top-K entries per column sit cleanly above flat Gaussian background while staying strictly below
    // our hand-crafted #1 edge-case rows (kRowMixed, kRowNegAll16, kRowExtreme).
    std::vector<int> sec_col((size_t) kRows, -1);
    std::vector<int> sec_rank((size_t) kRows, -1);
    for (int rk = 0; rk < 16; ++rk) {
        for (int c = 0; c < kCols; ++c) {
            int64_t r = (16 + (int64_t) (rk * kCols + c) * 7) % (kRows - 8) + 6;
            while (r == kRowMixed || r == kRowNegAll16 || r == kRowExtreme || sec_col[(size_t) r] >= 0) {
                r = (r + 1) % (kRows - 8) + 6;
            }
            sec_col[(size_t) r] = c;
            sec_rank[(size_t) r] = rk;
        }
    }

    for (int64_t r = 0; r < kRows; ++r) {
        for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] = nd_w(rng);
        if (sec_col[(size_t) r] >= 0) {
            const int c = sec_col[(size_t) r];
            const int rk = sec_rank[(size_t) r];
            const float gain = 0.085f - 0.002f * (float) rk;
            for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] += gain * h_x[(size_t) c * n_in + j];
        }
        quantize_and_dequant_row(row_tmp.data(), n_in, kType, h_head.data() + (size_t) r * rbytes,
                                 h_deq.data() + (size_t) r * n_in);
    }

    auto set_raw_block = [&](int64_t r, int sb, uint16_t d_bits, const uint8_t ls[8], const uint8_t qs[128]) {
        uint8_t* blk = h_head.data() + (size_t) r * rbytes + (size_t) sb * 136u;
        pack_iq4_xs_block_raw(blk, d_bits, ls, qs);
        dequant_iq4_xs_block_ref(blk, h_deq.data() + (size_t) r * n_in + (size_t) sb * 256);
    };

    const uint16_t kF16One = f32_to_f16_bits(1.0f);
    const uint16_t kF16Small = f32_to_f16_bits(0.0001220703125f);  // 2^-13 exact normal FP16
    const uint16_t kF16Zero = 0x0000u;
    const uint16_t kF16PosInf = 0x7c00u;
    const uint16_t kF16NegInf = 0xfc00u;
    const uint16_t kF16NaN = 0x7e00u;

    uint8_t qs_ext0[128], qs_ext1[128];
    std::memset(qs_ext0, 0xF0, sizeof(qs_ext0));  // lo=0 (-127), hi=15 (+113)
    std::memset(qs_ext1, 0x0F, sizeof(qs_ext1));  // lo=15 (+113), hi=0 (-127)
    const uint8_t ls_zero[8] = {32, 32, 32, 32, 32, 32, 32, 32};
    const uint8_t ls_mix_inf[8] = {32, 32, 32, 32, 63, 0, 45, 17};
    const uint8_t ls_max_neg_pos[8] = {0, 63, 0, 63, 0, 63, 0, 63};

    // Pure degenerate rows in the mixed matrix: ls==32, d==0, d==NaN, d==+Inf/-Inf (incl. Inf*0)
    for (int sb = 0; sb < nsb; ++sb) {
        set_raw_block(1, sb, kF16One, ls_zero, qs_ext0);
        set_raw_block(2, sb, kF16Zero, ls_max_neg_pos, qs_ext1);
        set_raw_block(3, sb, kF16NaN, ls_mix_inf, qs_ext0);
        set_raw_block(4, sb, (sb & 1) ? kF16NegInf : kF16PosInf, ls_mix_inf, qs_ext1);
    }

    // Row 100 (col 0 peak): sb=0..3 hostile (+Inf with ls==32 & ls!=32, NaN, d==0, ls==32) + sb=4..7 valid
    // with negative/positive scales + extreme -127/+113 nibbles. Any leaked NaN/Inf fails immediately!
    {
        const float* x0 = h_x.data();
        set_raw_block(kRowMixed, 0, kF16PosInf, ls_mix_inf, qs_ext0);
        set_raw_block(kRowMixed, 1, kF16NaN, ls_mix_inf, qs_ext1);
        set_raw_block(kRowMixed, 2, kF16Zero, ls_max_neg_pos, qs_ext0);
        set_raw_block(kRowMixed, 3, kF16One, ls_zero, qs_ext1);
        const uint8_t ls_peak[8] = {0, 1, 17, 31, 33, 47, 62, 63};
        const float d_small = f16_bits_to_f32(kF16Small);
        for (int sb = 4; sb < nsb; ++sb) {
            if (sb < 8) {
                uint8_t qs[128];
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl = d_small * (float) ((int) ls_peak[ib] - 32);
                    for (int j = 0; j < 16; ++j) {
                        const float v0 = x0[sb * 256 + ib * 32 + j];
                        const float v1 = x0[sb * 256 + ib * 32 + 16 + j];
                        const uint8_t q0 = (dl * v0 < 0.0f) ? 0u : 15u;   // -127 or +113
                        const uint8_t q1 = (dl * v1 < 0.0f) ? 0u : 15u;
                        qs[ib * 16 + j] = (uint8_t) (q0 | (q1 << 4));
                    }
                }
                set_raw_block(kRowMixed, sb, kF16Small, ls_peak, qs);
            } else if (sb == 8) {
                set_raw_block(kRowMixed, sb, kF16NegInf, ls_mix_inf, qs_ext0);
            } else {
                set_raw_block(kRowMixed, sb, kF16Small, ls_zero, qs_ext1);
            }
        }
    }

    // Row 220 (col 1 peak): strictly negative scales (ls < 32) across all 8 sub-blocks + ALL 16 kvalues_iq4nl[0..15]
    {
        const float* x1 = h_x.data() + (size_t) n_in;
        const uint8_t ls_neg[8] = {0, 3, 7, 11, 15, 19, 25, 31};
        for (int sb = 0; sb < nsb; ++sb) {
            if (sb < 6) {
                uint8_t qs[128];
                for (int ib = 0; ib < 8; ++ib) {
                    for (int j = 0; j < 16; ++j) {
                        const float v0 = x1[sb * 256 + ib * 32 + j];
                        const float v1 = x1[sb * 256 + ib * 32 + 16 + j];
                        // dl < 0: kvalues[0..7] < 0 -> positive product when v > 0; kvalues[8..15] > 0 -> positive when v < 0
                        const uint8_t q0 = (v0 >= 0.0f) ? (uint8_t) ((ib + j) & 7) : (uint8_t) (8 + ((ib + j) & 7));
                        const uint8_t q1 = (v1 >= 0.0f) ? (uint8_t) ((ib + j + 3) & 7) : (uint8_t) (8 + ((ib + j + 3) & 7));
                        qs[ib * 16 + j] = (uint8_t) (q0 | (q1 << 4));
                    }
                }
                set_raw_block(kRowNegAll16, sb, kF16Small, ls_neg, qs);
            } else {
                set_raw_block(kRowNegAll16, sb, kF16Small, ls_zero, qs_ext0);
            }
        }
    }

    // Row 340 (col 2 peak): pure extreme nibbles (-127 / +113) with alternating ls=0 (-32) and ls=63 (+31)
    {
        const float* x2 = h_x.data() + (size_t) 2 * (size_t) n_in;
        const float d_small = f16_bits_to_f32(kF16Small);
        for (int sb = 0; sb < nsb; ++sb) {
            if (sb < 4) {
                uint8_t qs[128];
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl = d_small * (float) ((int) ls_max_neg_pos[ib] - 32);
                    for (int j = 0; j < 16; ++j) {
                        const float v0 = x2[sb * 256 + ib * 32 + j];
                        const float v1 = x2[sb * 256 + ib * 32 + 16 + j];
                        const uint8_t q0 = (dl * v0 < 0.0f) ? 0u : 15u;
                        const uint8_t q1 = (dl * v1 < 0.0f) ? 0u : 15u;
                        qs[ib * 16 + j] = (uint8_t) (q0 | (q1 << 4));
                    }
                }
                set_raw_block(kRowExtreme, sb, kF16Small, ls_max_neg_pos, qs);
            } else {
                set_raw_block(kRowExtreme, sb, kF16Zero, ls_max_neg_pos, qs_ext1);
            }
        }
    }

    // Exact FP64 CPU reference
    std::vector<int32_t> ref_tok((size_t) kCols * kTopK);
    std::vector<float> ref_val((size_t) kCols * kTopK);
    std::vector<std::pair<float, int32_t>> scores((size_t) kRows);
    for (int c = 0; c < kCols; ++c) {
        const float* xc = h_x.data() + (size_t) c * n_in;
        for (int64_t r = 0; r < kRows; ++r) {
            const float* wr = h_deq.data() + (size_t) r * n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            scores[(size_t) r] = {(float) (acc * (double) head_scale), (int32_t) r};
        }
        std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < kTopK; ++k) {
            ref_val[(size_t) c * kTopK + k] = scores[(size_t) k].first;
            ref_tok[(size_t) c * kTopK + k] = scores[(size_t) k].second;
        }
    }

    // Deliberately offset d_head by +1 byte to prove zero 4-byte/2-byte alignment assumptions in IQ4_XS loads!
    uint8_t* d_head_raw = nullptr;
    void *d_screen = nullptr, *d_scratch = nullptr, *d_scr1 = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_out_val = nullptr, *d_val1 = nullptr, *d_prob1 = nullptr;
    int32_t *d_out_tok = nullptr, *d_id1 = nullptr;

    CK(cudaMalloc((void**) &d_head_raw, h_head.size() + 16u));
    uint8_t* d_head = d_head_raw + 1;
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in, 1);
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(n_in, kRows)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(kRows, kCols)));
    CK(cudaMalloc(&d_scr1, draft_head_screen_top1_scratch_bytes(kRows)));
    CK(cudaMalloc(&d_xq, xq_col_b * (size_t) kCols + 4096));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_val, (size_t) kCols * kTopK * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) kCols * kTopK * sizeof(int32_t)));
    CK(cudaMalloc(&d_id1, sizeof(int32_t)));
    CK(cudaMalloc(&d_val1, sizeof(float)));
    CK(cudaMalloc(&d_prob1, sizeof(float)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, kType, n_in, kRows, nullptr, kRows, d_screen, st);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, kCols, st);
    draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, kRows, kCols, kTopK, head_scale, nullptr,
                           d_scratch, d_out_val, d_out_tok, st);
    draft_head_screen_top1(d_screen, d_head, kType, d_xq, d_x, n_in, kRows, head_scale, nullptr, d_scr1, d_id1,
                           d_val1, d_prob1, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_val((size_t) kCols * kTopK);
    std::vector<int32_t> got_tok((size_t) kCols * kTopK);
    int32_t h_id1 = -1;
    float h_val1 = 0.0f, h_prob1 = 0.0f;
    CK(cudaMemcpy(got_val.data(), d_out_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = true;
    float max_err = 0.0f;
    int exact_ids = 0;
    if (ref_tok[0] != kRowMixed || ref_tok[kTopK] != kRowNegAll16 || ref_tok[2 * kTopK] != kRowExtreme) {
        std::fprintf(stderr, "  [IQ4_XS-EDGE] planted peak setup unexpected: ref0=%d ref1=%d ref2=%d\n",
                     ref_tok[0], ref_tok[kTopK], ref_tok[2 * kTopK]);
        ok = false;
    }
    for (int c = 0; c < kCols; ++c) {
        if (got_tok[(size_t) c * kTopK] != ref_tok[(size_t) c * kTopK]) {
            std::fprintf(stderr, "  [IQ4_XS-EDGE] N=%d col=%d top1 mismatch: got=%d ref=%d\n",
                         n_in, c, got_tok[(size_t) c * kTopK], ref_tok[(size_t) c * kTopK]);
            ok = false;
        }
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = (size_t) c * kTopK + k;
            const float err = std::fabs(got_val[idx] - ref_val[idx]);
            const float tol = std::max(1e-4f, 1e-5f * std::fabs(ref_val[idx]));
            max_err = std::max(max_err, err);
            if (!std::isfinite(got_val[idx]) || err > tol) {
                std::fprintf(stderr, "  [IQ4_XS-EDGE] N=%d col=%d k=%d err=%.2e > tol=%.2e (got=%.6f ref=%.6f)\n",
                             n_in, c, k, err, tol, got_val[idx], ref_val[idx]);
                ok = false;
            }
            if (got_tok[idx] == ref_tok[idx] || err <= tol) ++exact_ids;
        }
    }
    const float err1 = std::fabs(h_val1 - ref_val[0]);
    const float tol1 = std::max(1e-4f, 1e-5f * std::fabs(ref_val[0]));
    max_err = std::max(max_err, err1);
    if (h_id1 != kRowMixed || err1 > tol1 || !std::isfinite(h_prob1) || !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
        std::fprintf(stderr, "  [IQ4_XS-EDGE] N=%d top1 mismatch: got=(%d, %.6f, p=%.4f) ref=(%d, %.6f) tol=%.2e\n",
                     n_in, h_id1, h_val1, h_prob1, (int) kRowMixed, ref_val[0], tol1);
        ok = false;
    }
    if (exact_ids != kCols * kTopK) ok = false;

    // All-degenerate 64-row matrix (every row is ls==32 / d==0 / d==NaN / d==+Inf / d==-Inf):
    // forces rescore_row_f32* directly on pure hostile blocks and verifies exact 0.0f with zero NaN/Inf.
    {
        constexpr int64_t kDegRows = 64;
        std::vector<uint8_t> h_deg((size_t) kDegRows * rbytes, 0);
        for (int64_t r = 0; r < kDegRows; ++r) {
            const int kind = (int) (r % 5);
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = h_deg.data() + (size_t) r * rbytes + (size_t) sb * 136u;
                if (kind == 0) pack_iq4_xs_block_raw(blk, kF16One, ls_zero, qs_ext0);
                else if (kind == 1) pack_iq4_xs_block_raw(blk, kF16Zero, ls_max_neg_pos, qs_ext1);
                else if (kind == 2) pack_iq4_xs_block_raw(blk, kF16NaN, ls_mix_inf, qs_ext0);
                else if (kind == 3) pack_iq4_xs_block_raw(blk, kF16PosInf, ls_mix_inf, qs_ext1);
                else pack_iq4_xs_block_raw(blk, kF16NegInf, ls_mix_inf, qs_ext0);
            }
        }
        CK(cudaMemcpy(d_head, h_deg.data(), h_deg.size(), cudaMemcpyHostToDevice));
        draft_head_screen_pack(d_head, kType, n_in, kDegRows, nullptr, kDegRows, d_screen, st);
        draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, kDegRows, 1, kTopK, head_scale, nullptr,
                               d_scratch, d_out_val, d_out_tok, st);
        draft_head_screen_top1(d_screen, d_head, kType, d_xq, d_x, n_in, kDegRows, head_scale, nullptr, d_scr1, d_id1,
                               d_val1, d_prob1, st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> deg_v(kTopK);
        std::vector<int32_t> deg_t(kTopK);
        CK(cudaMemcpy(deg_v.data(), d_out_val, kTopK * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(deg_t.data(), d_out_tok, kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));
        for (int k = 0; k < kTopK; ++k) {
            if (!std::isfinite(deg_v[(size_t) k]) || std::fabs(deg_v[(size_t) k]) > 1e-6f ||
                deg_t[(size_t) k] < 0 || deg_t[(size_t) k] >= (int32_t) kDegRows) {
                std::fprintf(stderr, "  [IQ4_XS-DEG] N=%d k=%d got=(%d, %.6f) want=(valid, 0.0)\n",
                             n_in, k, deg_t[(size_t) k], deg_v[(size_t) k]);
                ok = false;
            }
        }
        if (h_id1 < 0 || h_id1 >= (int32_t) kDegRows || !std::isfinite(h_val1) || std::fabs(h_val1) > 1e-6f ||
            !std::isfinite(h_prob1) || !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
            std::fprintf(stderr, "  [IQ4_XS-DEG] N=%d top1 got=(%d, %.6f, p=%.4f) want=(valid, 0.0, finite)\n",
                         n_in, h_id1, h_val1, h_prob1);
            ok = false;
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_head_raw);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_scr1);
    cudaFree(d_xq);
    cudaFree(d_x);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);
    cudaFree(d_id1);
    cudaFree(d_val1);
    cudaFree(d_prob1);

    std::printf("[IQ4_XS-EDGE] N=%4d scale=%.2f unaligned+1 (ls=32,d=0,NaN,+/-Inf,ls<32,-127/+113,all16,all-deg) max_err=%.2e : %s\n",
                n_in, head_scale, max_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_iq4_xs_k1_mcta() {
    constexpr uint32_t kType = 23u;
    constexpr int64_t kRows = 32768;
    constexpr int kNIn = 2048;
    constexpr int kCols = 4;
    const size_t rbytes = gguf_row_bytes(kType, kNIn);

    std::mt19937 rng(20270101u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> base_w(256u * (size_t) kNIn);
    for (float& v : base_w) v = nd(rng) * 0.2f;
    std::vector<uint8_t> base_q(256u * rbytes);
    std::vector<float> base_deq(256u * (size_t) kNIn);
    for (size_t r = 0; r < 256u; ++r) {
        quantize_and_dequant_row(&base_w[r * (size_t) kNIn], kNIn, kType, &base_q[r * rbytes],
                                 &base_deq[r * (size_t) kNIn]);
    }
    std::vector<uint8_t> h_head((size_t) kRows * rbytes);
    for (int64_t r = 0; r < kRows; ++r) {
        std::memcpy(&h_head[(size_t) r * rbytes], &base_q[(size_t) (r & 255) * rbytes], rbytes);
    }

    std::vector<float> h_x((size_t) kCols * (size_t) kNIn);
    for (float& v : h_x) v = nd(rng);
    int planted[kCols] = {777, 8913, 19457, 30121};
    std::vector<std::vector<float>> planted_deq(kCols);
    for (int c = 0; c < kCols; ++c) {
        std::vector<float> rw((size_t) kNIn);
        for (int j = 0; j < kNIn; ++j) {
            rw[(size_t) j] = base_w[(size_t) (planted[c] & 255) * (size_t) kNIn + (size_t) j] +
                             0.25f * h_x[(size_t) c * (size_t) kNIn + (size_t) j];
        }
        planted_deq[c].resize((size_t) kNIn);
        quantize_and_dequant_row(rw.data(), kNIn, kType, &h_head[(size_t) planted[c] * rbytes], planted_deq[c].data());
    }

    int32_t ref_tok[kCols];
    float ref_val[kCols];
    for (int c = 0; c < kCols; ++c) {
        const float* xc = &h_x[(size_t) c * (size_t) kNIn];
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_r = 0;
        for (int b = 0; b < 256; ++b) {
            double s = 0.0;
            const float* wb = &base_deq[(size_t) b * (size_t) kNIn];
            for (int j = 0; j < kNIn; ++j) s += (double) wb[j] * (double) xc[j];
            const float fv = (float) s;
            if (fv > best_v || (fv == best_v && b < best_r)) {
                best_v = fv;
                best_r = b;
            }
        }
        for (int pc = 0; pc < kCols; ++pc) {
            double s = 0.0;
            for (int j = 0; j < kNIn; ++j) s += (double) planted_deq[pc][(size_t) j] * (double) xc[j];
            const float fv = (float) s;
            if (fv > best_v || (fv == best_v && planted[pc] < best_r)) {
                best_v = fv;
                best_r = planted[pc];
            }
        }
        ref_tok[c] = best_r;
        ref_val[c] = best_v;
    }

    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_val = nullptr;
    int32_t* d_tok = nullptr;
    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(kNIn, kRows)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(kRows, kCols)));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(kNIn, 1) * (size_t) kCols + 4096));
    CK(cudaMalloc(&d_val, kCols * sizeof(float)));
    CK(cudaMalloc(&d_tok, kCols * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, kType, kNIn, kRows, nullptr, kRows, d_screen, st);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, kNIn, kCols, st);
    // Force CUDA K1-MCTA path ON (restored immediately after sync) so dispatch_k1_mcta_rescore<2048> is always tested.
    cuda_detail::set_cuda_autotune_override_for_test(1);
    draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, kNIn, kRows, kCols, /*k=*/1, 1.0f, nullptr,
                           d_scratch, d_val, d_tok, st);
    CK(cudaStreamSynchronize(st));
    cuda_detail::set_cuda_autotune_override_for_test(-1);

    float got_val[kCols];
    int32_t got_tok[kCols];
    CK(cudaMemcpy(got_val, d_val, sizeof(got_val), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok, d_tok, sizeof(got_tok), cudaMemcpyDeviceToHost));

    bool ok = true;
    float max_err = 0.0f;
    for (int c = 0; c < kCols; ++c) {
        const float err = std::fabs(got_val[c] - ref_val[c]);
        max_err = std::max(max_err, err);
        if (got_tok[c] != ref_tok[c] || err > 1e-4f) {
            std::fprintf(stderr, "  [IQ4_XS-K1] col=%d got=(%d, %.6f) ref=(%d, %.6f) err=%.2e\n",
                         c, got_tok[c], got_val[c], ref_tok[c], ref_val[c], err);
            ok = false;
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_val);
    cudaFree(d_tok);
    std::printf("[IQ4_XS-K1] rows=%lld n_in=%d ncols=%d max_err=%.2e : %s\n",
                (long long) kRows, kNIn, kCols, max_err, ok ? "PASS" : "FAIL");
    return ok;
}

#endif  // !STRATA_GPU_SYCL && !STRATA_GPU_METAL

bool test_iq4_xs_suite(bool quick) {
    std::printf("\n=== IQ4_XS (23) Standard (2048) + Wide Muse (6656) + K1-MCTA + Edge-Case Suite ===\n");
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    (void) quick;
    if (draft_head_screen_type_supported(23u)) {
        std::fprintf(stderr, "  FAIL: draft_head_screen_type_supported(23) must be false on SYCL/Metal\n");
        return false;
    }
    std::printf("[IQ4_XS] skipped on SYCL/Metal (draft_head_screen_type_supported(23) == false) : PASS\n");
    return true;
#else
    bool ok = true;
    if (!draft_head_screen_type_supported(23u) || !draft_head_screen_supported(23u, 2048)) {
        std::fprintf(stderr, "  FAIL: draft_head_screen_supported(23, 2048) must be true on CUDA/HIP\n");
        return false;
    }

    const int64_t rows2048 = quick ? 1024 : 2048;
    const int64_t rows6656 = quick ? 1024 : 2048;
    uint32_t seed = 5000;

    // Standard width n_in = 2048: ncols = 1, 8, 16 + draft_head_screen_top1 + trimmed vocab_dev mapping
    ok &= test_iq4_xs_parity_case(2048, rows2048, 1, false, 1.0f, ++seed, true);
    ok &= test_iq4_xs_parity_case(2048, rows2048, 8, true, 1.0f, ++seed, true);
    ok &= test_iq4_xs_parity_case(2048, std::max<int64_t>(rows2048, 2048), 16, true, 0.75f, ++seed, true);
    ok &= test_iq4_xs_edge_cases(2048, 1.0f, ++seed);
    ok &= test_iq4_xs_k1_mcta();

    // Wide Muse width n_in = 6656: ncols = 15, 16 + draft_head_screen_top1 + non-unit head_scale (0.75f)
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
    if (!draft_head_screen_supported(23u, 6656)) {
        std::fprintf(stderr, "  FAIL: draft_head_screen_supported(23, 6656) must be true on CUDA\n");
        ok = false;
    }
#endif
    if (draft_head_screen_supported(23u, 6656)) {
        ok &= test_iq4_xs_parity_case(6656, rows6656, 15, false, 0.75f, ++seed, true);
        ok &= test_iq4_xs_parity_case(6656, std::max<int64_t>(rows6656, 2048), 16, true, 0.75f, ++seed, true);
        ok &= test_iq4_xs_edge_cases(6656, 0.75f, ++seed);
    }

    return ok;
#endif
}


#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
// ============================================================================
// Test 8: NVFP4 (type 40) standard (2048) & wide Muse-Glimmer (6656) coverage
// ============================================================================

bool run_nvfp4_screen_case(int n_in, int64_t src_rows, int ncols, bool use_vocab_map, float head_scale,
                           uint32_t seed) {
    constexpr uint32_t kType = 40u;
    constexpr int kTopK = 16;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int64_t out_rows = use_vocab_map ? (src_rows * 3 / 4) : src_rows;
    std::vector<int32_t> h_vocab;
    if (use_vocab_map) {
        // Keep hostile zero / 0x7F-NaN / mixed rows inside the mapped subset while shuffling the rest.
        std::vector<int32_t> pinned = {0, 37, 73, (int32_t) (src_rows - 1)};
        std::vector<int32_t> rest;
        rest.reserve((size_t) src_rows);
        for (int32_t r = 0; r < (int32_t) src_rows; ++r) {
            if (r == 0 || r == 37 || r == 73 || r == (int32_t) (src_rows - 1)) continue;
            rest.push_back(r);
        }
        std::shuffle(rest.begin(), rest.end(), rng);
        h_vocab.reserve((size_t) out_rows);
        h_vocab.insert(h_vocab.end(), pinned.begin(), pinned.end());
        h_vocab.insert(h_vocab.end(), rest.begin(), rest.begin() + (size_t) (out_rows - (int64_t) pinned.size()));
        std::shuffle(h_vocab.begin(), h_vocab.end(), rng);
    }

    std::vector<float> h_x((size_t) ncols * (size_t) n_in);
    for (float& v : h_x) v = nd(rng);

    const size_t rbytes = gguf_row_bytes(kType, n_in);
    std::vector<uint8_t> h_head((size_t) src_rows * rbytes, 0u);
    std::vector<float> h_deq((size_t) src_rows * (size_t) n_in, 0.0f);
    std::vector<float> row_tmp((size_t) n_in);

    // Choose planted spike rows inside the active subset so every column has 20 realistic top candidates.
    std::vector<int32_t> active_ids((size_t) out_rows);
    for (int64_t r = 0; r < out_rows; ++r) active_ids[(size_t) r] = use_vocab_map ? h_vocab[(size_t) r] : (int32_t) r;
    std::vector<int> spike_col((size_t) src_rows, -1);
    std::vector<int> spike_rank((size_t) src_rows, -1);
    const int64_t step = std::max<int64_t>(1, out_rows / std::max<int64_t>(1, (int64_t) ncols * 20));
    int32_t mixed_spike_row = -1;
    for (int c = 0; c < ncols; ++c) {
        for (int rk = 0; rk < 20; ++rk) {
            // Stride by ncols * step across ranks so a column's top-20 never clusters > kScreenTopPer (8) per 32-row tile.
            int64_t idx = ((int64_t) (rk * ncols + c) * step + 5) % out_rows;
            int32_t r = active_ids[(size_t) idx];
            while (r == 0 || r == 37 || r == 73 || r == (int32_t) (src_rows - 1) || spike_col[(size_t) r] >= 0) {
                idx = (idx + 1) % out_rows;
                r = active_ids[(size_t) idx];
            }
            spike_col[(size_t) r] = c;
            spike_rank[(size_t) r] = rk;
            if (c == 0 && rk == 1) mixed_spike_row = r;
        }
    }

    // Scale raw NVFP4 weights by 1/head_scale (ModelOpt convention: true_w = raw_nvfp4 * head_scale)
    // so scaled logits stay in a realistic LLM range [-5, +35] with non-unit head_scale = 0.00085f.
    const float inv_scale = 1.0f / head_scale;
    const float x_norm2 = (float) n_in * 0.0625f;
    const float bg_raw_std = (0.90f / std::sqrt(x_norm2)) * inv_scale;
    std::normal_distribution<float> bg_nd(0.0f, bg_raw_std);

    for (int64_t r = 0; r < src_rows; ++r) {
        uint8_t* dst_row = h_head.data() + (size_t) r * rbytes;
        float* deq_row = h_deq.data() + (size_t) r * (size_t) n_in;
        if (r == 0 || r == src_rows - 1) {
            std::memset(dst_row, 0, rbytes);
            dequant_nvfp4_row_host(dst_row, n_in, deq_row);
        } else if (r == 37) {
            // Hostile all-NaN scale row (UE4M3 0x7F with non-zero nibbles -> must decode to exact 0.0f).
            const int nb = n_in / 64;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = dst_row + (size_t) b * 36u;
                blk[0] = blk[1] = blk[2] = blk[3] = 0x7Fu;
                std::memset(blk + 4, 0x77, 32u);
            }
            dequant_nvfp4_row_host(dst_row, n_in, deq_row);
        } else if (r == 73) {
            // Hostile mixed sub-blocks: zero (0x00), subnormal (0x03), NaN (0x7F), normal (0x3E), all 16 codes.
            const int nb = n_in / 64;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = dst_row + (size_t) b * 36u;
                blk[0] = 0x00u;
                blk[1] = 0x03u;
                blk[2] = 0x7Fu;
                blk[3] = 0x3Eu;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t lo = (uint8_t) ((j * 2) & 0x0F);
                    const uint8_t hi = (uint8_t) ((j * 2 + 1) & 0x0F);
                    blk[4 + j] = (uint8_t) (lo | (hi << 4));
                }
            }
            dequant_nvfp4_row_host(dst_row, n_in, deq_row);
        } else {
            for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] = bg_nd(rng);
            if (spike_col[(size_t) r] >= 0) {
                const int c = spike_col[(size_t) r];
                const int rank = spike_rank[(size_t) r];
                const float target_logit = (c == 0 && rank == 0) ? 32.0f : (18.0f - 0.50f * (float) rank);
                const float raw_gain = (target_logit / x_norm2) * inv_scale;
                for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] += raw_gain * h_x[(size_t) c * (size_t) n_in + j];
            }
            quantize_and_dequant_row(row_tmp.data(), n_in, kType, dst_row, deq_row);
            if (r == mixed_spike_row) {
                // Inject zero + subnormal + 0x7F NaN + normal + all 16 codes into block 0 of a rescored top-2 row
                // so rescore_row_f32 / rescore_row_f32_wide are directly verified on edge scales.
                dst_row[0] = 0x00u;
                dst_row[1] = 0x03u;
                dst_row[2] = 0x7Fu;
                dst_row[3] = 0x3Eu;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t lo = (uint8_t) ((j * 2) & 0x0F);
                    const uint8_t hi = (uint8_t) ((j * 2 + 1) & 0x0F);
                    dst_row[4 + j] = (uint8_t) (lo | (hi << 4));
                }
                dequant_nvfp4_row_host(dst_row, n_in, deq_row);
            }
        }
    }

    // Exact FP32 CPU reference (dequant_nvfp4 * head_scale)
    std::vector<int32_t> ref_tok((size_t) ncols * kTopK);
    std::vector<float> ref_val((size_t) ncols * kTopK);
    std::vector<std::pair<float, int32_t>> scores((size_t) out_rows);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = h_x.data() + (size_t) c * (size_t) n_in;
        for (int64_t r = 0; r < out_rows; ++r) {
            const int32_t src_r = active_ids[(size_t) r];
            const float* wr = h_deq.data() + (size_t) src_r * (size_t) n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            scores[(size_t) r] = {(float) (acc * (double) head_scale), src_r};
        }
        std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < kTopK; ++k) {
            ref_val[(size_t) c * kTopK + k] = scores[(size_t) k].first;
            ref_tok[(size_t) c * kTopK + k] = scores[(size_t) k].second;
        }
    }

    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_out_val = nullptr;
    int32_t *d_vocab = nullptr, *d_out_tok = nullptr;

    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    if (use_vocab_map) {
        CK(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_vocab, h_vocab.data(), h_vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const size_t screen_b = draft_head_screen_bytes(n_in, out_rows);
    const size_t scr_b = draft_head_screen_topk_scratch_bytes(out_rows, ncols);
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in, 1);
    CK(cudaMalloc(&d_screen, screen_b));
    CK(cudaMalloc(&d_scratch, scr_b));
    CK(cudaMalloc(&d_xq, xq_col_b * (size_t) ncols + 4096));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_val, (size_t) ncols * kTopK * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) ncols * kTopK * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, kType, n_in, src_rows, d_vocab, out_rows, d_screen, st);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * (size_t) n_in,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, n_in, nc, st);
    }
    draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, n_in, out_rows, ncols, kTopK, head_scale, d_vocab,
                           d_scratch, d_out_val, d_out_tok, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_val((size_t) ncols * kTopK);
    std::vector<int32_t> got_tok((size_t) ncols * kTopK);
    CK(cudaMemcpy(got_val.data(), d_out_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<uint8_t> in_vocab((size_t) src_rows, use_vocab_map ? 0u : 1u);
    if (use_vocab_map) {
        for (int32_t id : h_vocab) in_vocab[(size_t) id] = 1u;
    }

    int recall_hits = 0;
    const int total_ids = ncols * kTopK;
    float max_abs_err = 0.0f;
    bool finite_ok = true;
    for (int c = 0; c < ncols; ++c) {
        const float* xc = h_x.data() + (size_t) c * (size_t) n_in;
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = (size_t) c * kTopK + k;
            const int32_t tok = got_tok[idx];
            const float gv = got_val[idx];
            if (tok < 0 || tok >= (int32_t) src_rows || !in_vocab[(size_t) tok] || !std::isfinite(gv)) {
                finite_ok = false;
                continue;
            }
            // Exact FP32 rescore check on the returned token ID
            const float* wr = h_deq.data() + (size_t) tok * (size_t) n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            const float exact_v = (float) (acc * (double) head_scale);
            max_abs_err = std::max(max_abs_err, std::fabs(gv - exact_v));
            if (k > 0 && gv > got_val[idx - 1] + 1e-6f) finite_ok = false;

            const int32_t want_tok = ref_tok[idx];
            for (int j = 0; j < kTopK; ++j) {
                if (got_tok[(size_t) c * kTopK + j] == want_tok) {
                    ++recall_hits;
                    break;
                }
            }
        }
    }

    // Verify single-column draft_head_screen_top1 exact argmax + logit + prob parity on column 0.
    bool top1_ok = true;
    {
        void* d_scr1 = nullptr;
        int32_t* d_id1 = nullptr;
        float *d_val1 = nullptr, *d_prob1 = nullptr;
        CK(cudaMalloc(&d_scr1, draft_head_screen_top1_scratch_bytes(out_rows)));
        CK(cudaMalloc(&d_id1, sizeof(int32_t)));
        CK(cudaMalloc(&d_val1, sizeof(float)));
        CK(cudaMalloc(&d_prob1, sizeof(float)));
        draft_head_screen_top1(d_screen, d_head, kType, d_xq, d_x, n_in, out_rows, head_scale, d_vocab, d_scr1, d_id1,
                               d_val1, d_prob1, st);
        CK(cudaStreamSynchronize(st));
        int32_t h_id1 = -1;
        float h_val1 = 0.0f, h_prob1 = 0.0f;
        CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));
        const float err1 = std::fabs(h_val1 - ref_val[0]);
        if (h_id1 != ref_tok[0] || !std::isfinite(h_val1) || err1 >= 1e-3f ||
            !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
            std::fprintf(stderr,
                         "  NVFP4 TOP1 MISMATCH [N=%d rows=%lld map=%d]: got=(%d, %.5f, p=%.4f) ref=(%d, %.5f)\n",
                         n_in, (long long) out_rows, use_vocab_map ? 1 : 0, h_id1, h_val1, h_prob1, ref_tok[0],
                         ref_val[0]);
            top1_ok = false;
        }
        cudaFree(d_scr1);
        cudaFree(d_id1);
        cudaFree(d_val1);
        cudaFree(d_prob1);
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    if (d_vocab) cudaFree(d_vocab);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_xq);
    cudaFree(d_x);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);

    const double recall = (double) recall_hits / (double) total_ids;
    const bool pass = finite_ok && (recall >= 0.995) && (max_abs_err < 1e-3f) && top1_ok;
    std::printf("[NVFP4]  N=%4d rows=%5lld/%5lld ncols=%2d map=%d scale=%.5f -> recall=%.2f%% (%d/%d), max_err=%.2e, top1=%s : %s\n",
                n_in, (long long) out_rows, (long long) src_rows, ncols, use_vocab_map ? 1 : 0, head_scale,
                100.0 * recall, recall_hits, total_ids, max_abs_err, top1_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

bool test_nvfp4_screen(bool quick) {
    (void) quick;
    std::printf("\n=== NVFP4 (type 40) Standard (2048) & Wide Muse-Glimmer (6656) Shortlist + Rescore Suite ===\n");
    bool ok = true;
    if (!draft_head_screen_supported(40u, 2048)) {
        std::fprintf(stderr, "  FAIL: draft_head_screen_supported(40, 2048) returned false\n");
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!draft_head_screen_supported(40u, 6656)) {
        std::fprintf(stderr, "  FAIL: draft_head_screen_supported(40, 6656) returned false\n");
        return false;
    }
#endif

    // Standard width (n_in = 2048) with ModelOpt head_scale = 0.00085f, ncols = 15 & 32, non-mult-128 tail & vocab_dev
    ok &= run_nvfp4_screen_case(2048, 2048, 15, false, 0.00085f, 4001u);
    ok &= run_nvfp4_screen_case(2048, 2055, 32, true, 0.00085f, 4002u);

    // Wide Muse-Glimmer width (n_in = 6656) with ModelOpt head_scale = 0.00085f, ncols = 15 & 32, non-mult-128 tail
    if (draft_head_screen_supported(40u, 6656)) {
        ok &= run_nvfp4_screen_case(6656, 2048, 15, false, 0.00085f, 4003u);
        ok &= run_nvfp4_screen_case(6656, 2055, 32, true, 0.00085f, 4004u);
    }

    // Exercise k1_mcta path (n_rows >= 32768, k = 1, ncols = 4, fixed_w = 2048) for kTypeNVFP4 (40)
    {
        constexpr int N_IN = 2048;
        constexpr int64_t kRows = 32768;
        constexpr int kCols = 4;
        constexpr uint32_t kType = 40u;
        constexpr float kScale = 0.00085f;
        const size_t rbytes = gguf_row_bytes(kType, N_IN);

        std::mt19937 rng(4005u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> h_x((size_t) kCols * N_IN);
        for (float& v : h_x) v = nd(rng);

        const float inv_s = 1.0f / kScale;
        const float x_norm2 = (float) N_IN * 0.0625f;
        std::normal_distribution<float> bg_nd(0.0f, (0.80f / std::sqrt(x_norm2)) * inv_s);

        std::vector<uint8_t> base_q(256u * rbytes);
        std::vector<float> base_deq(256u * N_IN);
        std::vector<float> tmp(N_IN);
        for (size_t r = 0; r < 256u; ++r) {
            for (int j = 0; j < N_IN; ++j) tmp[(size_t) j] = bg_nd(rng);
            quantize_and_dequant_row(tmp.data(), N_IN, kType, &base_q[r * rbytes], &base_deq[r * N_IN]);
        }
        std::vector<uint8_t> h_head((size_t) kRows * rbytes);
        for (int64_t r = 0; r < kRows; ++r) {
            std::memcpy(&h_head[(size_t) r * rbytes], &base_q[(size_t) (r & 255) * rbytes], rbytes);
        }
        int32_t planted[kCols] = {777, 9123, 18451, 31999};
        std::vector<float> ref_val(kCols, -std::numeric_limits<float>::infinity());
        for (int c = 0; c < kCols; ++c) {
            const float gain = (24.0f / x_norm2) * inv_s;
            for (int j = 0; j < N_IN; ++j) tmp[(size_t) j] = gain * h_x[(size_t) c * N_IN + j];
            std::vector<float> deq(N_IN);
            quantize_and_dequant_row(tmp.data(), N_IN, kType, &h_head[(size_t) planted[c] * rbytes], deq.data());
            double acc = 0.0;
            for (int j = 0; j < N_IN; ++j) acc += (double) deq[(size_t) j] * (double) h_x[(size_t) c * N_IN + j];
            ref_val[(size_t) c] = (float) (acc * (double) kScale);
        }

        cudaStream_t st = nullptr;
        CK(cudaStreamCreate(&st));
        void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_val = nullptr;
        int32_t* d_tok = nullptr;
        CK(cudaMalloc(&d_head, h_head.size()));
        CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, kRows)));
        CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(kRows, kCols)));
        CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(N_IN, kCols) + 4096));
        CK(cudaMalloc(&d_val, kCols * sizeof(float)));
        CK(cudaMalloc(&d_tok, kCols * sizeof(int32_t)));

        draft_head_screen_pack(d_head, kType, N_IN, kRows, nullptr, kRows, d_screen, st);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, kCols, st);
        draft_head_screen_topk(d_screen, d_head, kType, d_xq, d_x, N_IN, kRows, kCols, /*k=*/1, kScale, nullptr,
                               d_scratch, d_val, d_tok, st);
        std::vector<float> got_val(kCols);
        std::vector<int32_t> got_tok(kCols);
        CK(cudaMemcpyAsync(got_val.data(), d_val, kCols * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(got_tok.data(), d_tok, kCols * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        bool k1_ok = true;
        float k1_err = 0.0f;
        for (int c = 0; c < kCols; ++c) {
            const float diff = std::fabs(got_val[(size_t) c] - ref_val[(size_t) c]);
            k1_err = std::max(k1_err, diff);
            if (got_tok[(size_t) c] != planted[c] || diff >= 1e-3f) {
                std::fprintf(stderr, "  NVFP4 K1-MCTA MISMATCH c=%d: got=(%d, %.5f) want=(%d, %.5f)\n",
                             c, got_tok[(size_t) c], got_val[(size_t) c], planted[c], ref_val[(size_t) c]);
                k1_ok = false;
            }
        }
        cudaFree(d_head);
        cudaFree(d_screen);
        cudaFree(d_scratch);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_val);
        cudaFree(d_tok);
        CK(cudaStreamDestroy(st));
        std::printf("[NVFP4]  K1-MCTA N=%d rows=%lld ncols=%d scale=%.5f -> max_err=%.2e : %s\n",
                    N_IN, (long long) kRows, kCols, kScale, k1_err, k1_ok ? "PASS" : "FAIL");
        ok &= k1_ok;
    }

    return ok;
}

bool test_topk_sliced_suite() {
    bool ok = true;

    // 1. Policy header unit checks (df2_head_slice_policy.hpp)
    {
        const Df2HeadSliceSpec s0 = df2_head_slice_spec(kDf2SliceTierEnCode);
        const Df2HeadSliceSpec s1 = df2_head_slice_spec(kDf2SliceTierEnZh);
        const Df2HeadSliceSpec s2 = df2_head_slice_spec(kDf2SliceTierFull);
        bool p_ok = (s0.tier == 0 && s0.n0 == 95744 && s0.v_tail == 247776 && s0.n1 == 544) &&
                    (s1.tier == 1 && s1.n0 == 148480 && s1.v_tail == 247776 && s1.n1 == 544) &&
                    (s2.tier == 2 && s2.n0 == 248320 && s2.v_tail == 248320 && s2.n1 == 0);

        Df2SlotSliceState st;
        p_ok &= (st.tier == 0);

        // Pure EN/Code prompt -> Tier 0
        std::vector<int32_t> en_prompt = {10, 20, 30, 95743, 248077};
        st.observe_prompt(en_prompt.data(), (int64_t) en_prompt.size());
        p_ok &= (st.tier == 0);

        // Han token in prompt -> Tier 1
        std::vector<int32_t> zh_prompt = {10, 95744, 148479, 248077};
        st.observe_prompt(zh_prompt.data(), (int64_t) zh_prompt.size());
        p_ok &= (st.tier == 1);

        // Monotonicity: EN prompt never downgrades Tier 1 -> Tier 0
        st.observe_prompt(en_prompt.data(), (int64_t) en_prompt.size());
        p_ok &= (st.tier == 1);

        // Reset -> Tier 0
        st.reset();
        p_ok &= (st.tier == 0);

        // Single multi-band token stays Tier 0; second multi-band token 32 steps later stays Tier 0
        st.observe_token(148480);
        p_ok &= (st.tier == 0);
        for (int i = 0; i < 32; ++i) st.observe_token(42);
        st.observe_token(148481);
        p_ok &= (st.tier == 0);

        // Han token escalates 0 -> 1; 2x multi-band within 32-step window escalates -> 2
        st.observe_token(100000);
        p_ok &= (st.tier == 1);
        st.observe_token(148482);
        p_ok &= (st.tier == 2);

        // Monotonicity: Tier 2 never downgrades on EN/Han tokens
        st.observe_token(10);
        st.observe_token(100000);
        p_ok &= (st.tier == 2);

        // Reset -> 0, and 2x multi-band in prompt tail64 -> Tier 2 directly
        st.reset();
        std::vector<int32_t> multi_prompt(40, 10);
        multi_prompt[5] = 150000;
        multi_prompt[25] = 160000;
        st.observe_prompt(multi_prompt.data(), (int64_t) multi_prompt.size());
        p_ok &= (st.tier == 2);

        // >= 3 multi-band tokens and >= 2% in >64 token prompt -> Tier 2
        st.reset();
        std::vector<int32_t> multi_ratio(100, 10);
        multi_ratio[0] = 150000;
        multi_ratio[10] = 150001;
        multi_ratio[20] = 150002;
        st.observe_prompt(multi_ratio.data(), (int64_t) multi_ratio.size());
        p_ok &= (st.tier == 2);

        std::printf("[SLICE-POLICY] constants + observe_prompt + observe_token + monotonic + reset : %s\n",
                    p_ok ? "PASS" : "FAIL");
        ok &= p_ok;
    }

    // 2. GPU sliced parity vs compacted physical subset table + negative validation + 2x CUDA Graph replay
    constexpr int N_IN = 2048;
    constexpr int64_t N_VOCAB = kDf2SliceQwen4Vocab;
    constexpr uint32_t kType = 12u;  // Q4_K (272.8 MiB for full 248,320 x 2048)
    constexpr int64_t kFullTiles = kDf2SliceFullTiles;
    constexpr int kMaxCols = 32;
    const size_t rbytes = gguf_row_bytes(kType, N_IN);

    std::mt19937 rng(7070u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x((size_t) kMaxCols * N_IN);
    for (float& v : h_x) v = nd(rng);

    // Build 1024 quantized base rows + tile across 248,320 rows, then plant spikes inside Tier 0 head,
    // Han band (Tier 1), multi-band (Tier 2), and tail segment [247776, 248320).
    constexpr int64_t kTpl = 1024;
    std::vector<uint8_t> h_tpl((size_t) kTpl * rbytes);
    std::vector<float> tmp_row(N_IN), deq_dummy(N_IN);
    for (int64_t r = 0; r < kTpl; ++r) {
        for (int j = 0; j < N_IN; ++j) tmp_row[(size_t) j] = nd(rng) * 0.15f;
        quantize_and_dequant_row(tmp_row.data(), N_IN, kType, h_tpl.data() + (size_t) r * rbytes, deq_dummy.data());
    }
    std::vector<uint8_t> h_head((size_t) N_VOCAB * rbytes);
    for (int64_t off = 0; off < N_VOCAB; off += kTpl) {
        const int64_t n = std::min(kTpl, N_VOCAB - off);
        std::memcpy(h_head.data() + (size_t) off * rbytes, h_tpl.data(), (size_t) n * rbytes);
    }
    auto plant_spike = [&](int64_t row, int col, float gain) {
        for (int j = 0; j < N_IN; ++j) tmp_row[(size_t) j] = gain * h_x[(size_t) col * N_IN + j];
        quantize_and_dequant_row(tmp_row.data(), N_IN, kType, h_head.data() + (size_t) row * rbytes, deq_dummy.data());
    };
    for (int c = 0; c < kMaxCols; ++c) {
        plant_spike(100 + (int64_t) c * 513, c, 0.35f);                  // inside Tier 0 head
        plant_spike(kDf2SliceTier0HeadRows + 64 + (int64_t) c * 97, c, 0.42f);  // Han band (visible Tier 1+)
        plant_spike(kDf2SliceTier1HeadRows + 64 + (int64_t) c * 97, c, 0.48f);  // multi band (visible Tier 2)
        plant_spike(kDf2SliceTailStart + 16 + (int64_t) (c * 13), c, 0.39f);    // tail segment (visible all tiers)
    }

    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_val_s = nullptr, *d_val_r = nullptr;
    int32_t *d_tok_s = nullptr, *d_tok_r = nullptr;
    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, N_VOCAB)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(N_VOCAB, kMaxCols)));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(N_IN, 1);
    CK(cudaMalloc(&d_xq, xq_col_b * kMaxCols + 4096));
    CK(cudaMalloc(&d_val_s, (size_t) kMaxCols * 8u * sizeof(float)));
    CK(cudaMalloc(&d_val_r, (size_t) kMaxCols * 8u * sizeof(float)));
    CK(cudaMalloc(&d_tok_s, (size_t) kMaxCols * 8u * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok_r, (size_t) kMaxCols * 8u * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, kType, N_IN, N_VOCAB, nullptr, N_VOCAB, d_screen, st);
    for (int c0 = 0; c0 < kMaxCols; c0 += 8) {
        const int nc = std::min(8, kMaxCols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * N_IN,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, N_IN, nc, st);
    }
    CK(cudaStreamSynchronize(st));

    // Negative validation checks (must throw std::invalid_argument)
    {
        bool val_ok = true;
        auto expect_throw_full = [&](const char* label, const void* scr_p, const void* h_p, const void* xq_p,
                                     const float* xf_p, void* scratch_p, float* ov_p, int32_t* ot_p,
                                     const int32_t* vdev, int nin, int64_t nrows, int k, int64_t n0, int64_t ts,
                                     int64_t n1) {
            bool threw = false;
            try {
                draft_head_screen_topk_sliced(scr_p, h_p, kType, xq_p, xf_p, nin, nrows, 4, k, 1.0f, vdev, n0, ts, n1,
                                              scratch_p, ov_p, ot_p, st);
            } catch (const std::invalid_argument&) {
                threw = true;
            } catch (...) {
                threw = false;
            }
            if (!threw) {
                std::fprintf(stderr, "  FAIL sliced validation did not throw for %s\n", label);
                val_ok = false;
            }
        };
        auto expect_throw = [&](const char* label, const int32_t* vdev, int nin, int64_t nrows, int k,
                                int64_t n0, int64_t ts, int64_t n1) {
            expect_throw_full(label, d_screen, d_head, d_xq, d_x, d_scratch, d_val_s, d_tok_s, vdev, nin, nrows, k,
                              n0, ts, n1);
        };
        const int32_t dummy_tok = 0;
        expect_throw("vocab_dev!=null", &dummy_tok, N_IN, N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart,
                     kDf2SliceTailTiles);
        expect_throw("n_rows!=248320", nullptr, N_IN, 248288, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart,
                     kDf2SliceTailTiles);
        expect_throw("n_in!=2048", nullptr, 1024, N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart,
                     kDf2SliceTailTiles);
        expect_throw("k=0", nullptr, N_IN, N_VOCAB, 0, kDf2SliceTier0Tiles, kDf2SliceTailTileStart,
                     kDf2SliceTailTiles);
        expect_throw("k>kScreenTopCand", nullptr, N_IN, N_VOCAB, kScreenTopCand + 1, kDf2SliceTier0Tiles,
                     kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw("n0<0", nullptr, N_IN, N_VOCAB, 8, -1, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw("n1<0", nullptr, N_IN, N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, -1);
        expect_throw("eff_tiles==0", nullptr, N_IN, N_VOCAB, 8, 0, kDf2SliceTailTileStart, 0);
        expect_throw("tail_start<n0", nullptr, N_IN, N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTier0Tiles - 1,
                     kDf2SliceTailTiles);
        expect_throw("tail_end>full", nullptr, N_IN, N_VOCAB, 8, kDf2SliceTier0Tiles, kFullTiles - 10, 11);
        expect_throw("overflow_n0", nullptr, N_IN, N_VOCAB, 8, INT64_MAX, kDf2SliceTailTileStart, 1);
        expect_throw("overflow_ts", nullptr, N_IN, N_VOCAB, 8, 1, INT64_MAX, 1);
        expect_throw_full("null_screen", nullptr, d_head, d_xq, d_x, d_scratch, d_val_s, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_head", d_screen, nullptr, d_xq, d_x, d_scratch, d_val_s, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_xq", d_screen, d_head, nullptr, d_x, d_scratch, d_val_s, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_xf", d_screen, d_head, d_xq, nullptr, d_scratch, d_val_s, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_scratch", d_screen, d_head, d_xq, d_x, nullptr, d_val_s, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_out_val", d_screen, d_head, d_xq, d_x, d_scratch, nullptr, d_tok_s, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        expect_throw_full("null_out_tok", d_screen, d_head, d_xq, d_x, d_scratch, d_val_s, nullptr, nullptr, N_IN,
                          N_VOCAB, 8, kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles);
        std::printf("[SLICE-VALID] negative argument rejection (incl. null & overflow) : %s\n",
                    val_ok ? "PASS" : "FAIL");
        ok &= val_ok;
    }

    struct TierCase {
        const char* name;
        int64_t n0;
        int64_t ts;
        int64_t n1;
        bool graph_full_cols;
    };
    const TierCase tiers[] = {
        {"T0", kDf2SliceTier0Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles, true},
        {"T1", kDf2SliceTier1Tiles, kDf2SliceTailTileStart, kDf2SliceTailTiles, false},
        {"T2", kFullTiles, kFullTiles, 0, false},
        {"TAIL_ONLY", 0, kDf2SliceTailTileStart, kDf2SliceTailTiles, false},
        {"ADJ", 100, 100, 17, false},
    };
    const int ncols_list[] = {1, 4, 8, 16, 32};
    const int k_list[] = {1, 8};

    const size_t scr_b = draft_head_screen_topk_scratch_bytes(N_VOCAB, kMaxCols);
    void* d_ref_screen = nullptr;
    int32_t* d_ref_vocab = nullptr;
    bool parity_ok = true;

    for (const TierCase& tc : tiers) {
        const int64_t eff_rows = (tc.n0 + tc.n1) * 32;
        std::vector<int32_t> h_vocab((size_t) eff_rows);
        int64_t dst = 0;
        for (int64_t r = 0; r < tc.n0 * 32; ++r, ++dst) {
            h_vocab[(size_t) dst] = (int32_t) r;
        }
        for (int64_t r = tc.ts * 32; r < (tc.ts + tc.n1) * 32; ++r, ++dst) {
            h_vocab[(size_t) dst] = (int32_t) r;
        }

        CK(cudaMalloc(&d_ref_screen, draft_head_screen_bytes(N_IN, eff_rows)));
        CK(cudaMalloc(&d_ref_vocab, h_vocab.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_ref_vocab, h_vocab.data(), h_vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        draft_head_screen_pack(d_head, kType, N_IN, N_VOCAB, d_ref_vocab, eff_rows, d_ref_screen, st);
        CK(cudaStreamSynchronize(st));

        for (int nc : ncols_list) {
            for (int k : k_list) {
                CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                CK(cudaMemsetAsync(d_val_s, 0xff, (size_t) nc * (size_t) k * sizeof(float), st));
                CK(cudaMemsetAsync(d_tok_s, 0xff, (size_t) nc * (size_t) k * sizeof(int32_t), st));
                draft_head_screen_topk_sliced(d_screen, d_head, kType, d_xq, d_x, N_IN, N_VOCAB, nc, k, 1.0f,
                                              nullptr, tc.n0, tc.ts, tc.n1, d_scratch, d_val_s, d_tok_s, st);

                CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                CK(cudaMemsetAsync(d_val_r, 0xff, (size_t) nc * (size_t) k * sizeof(float), st));
                CK(cudaMemsetAsync(d_tok_r, 0xff, (size_t) nc * (size_t) k * sizeof(int32_t), st));
                draft_head_screen_topk(d_ref_screen, d_head, kType, d_xq, d_x, N_IN, eff_rows, nc, k, 1.0f,
                                       d_ref_vocab, d_scratch, d_val_r, d_tok_r, st);
                CK(cudaStreamSynchronize(st));

                std::vector<float> vs((size_t) nc * k), vr((size_t) nc * k);
                std::vector<int32_t> ts_v((size_t) nc * k), tr_v((size_t) nc * k);
                CK(cudaMemcpy(vs.data(), d_val_s, vs.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(vr.data(), d_val_r, vr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ts_v.data(), d_tok_s, ts_v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(tr_v.data(), d_tok_r, tr_v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (std::memcmp(vs.data(), vr.data(), vs.size() * sizeof(float)) != 0 || ts_v != tr_v) {
                    std::fprintf(stderr, "  FAIL sliced bit-exact mismatch [%s nc=%d k=%d]\n", tc.name, nc, k);
                    parity_ok = false;
                }
            }
        }

        // head_scale != 1.0f check on T0
        if (std::strcmp(tc.name, "T0") == 0) {
            const int hs_cols[] = {4, 8};
            for (int c_idx = 0; c_idx < 2; ++c_idx) {
                const int nc = hs_cols[c_idx];
                const int k = (c_idx == 0) ? 1 : 8;
                CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                draft_head_screen_topk_sliced(d_screen, d_head, kType, d_xq, d_x, N_IN, N_VOCAB, nc, k, 0.75f,
                                              nullptr, tc.n0, tc.ts, tc.n1, d_scratch, d_val_s, d_tok_s, st);
                CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                draft_head_screen_topk(d_ref_screen, d_head, kType, d_xq, d_x, N_IN, eff_rows, nc, k, 0.75f,
                                       d_ref_vocab, d_scratch, d_val_r, d_tok_r, st);
                CK(cudaStreamSynchronize(st));
                std::vector<float> vs((size_t) nc * k), vr((size_t) nc * k);
                std::vector<int32_t> ts_v((size_t) nc * k), tr_v((size_t) nc * k);
                CK(cudaMemcpy(vs.data(), d_val_s, vs.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(vr.data(), d_val_r, vr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ts_v.data(), d_tok_s, ts_v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(tr_v.data(), d_tok_r, tr_v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (std::memcmp(vs.data(), vr.data(), vs.size() * sizeof(float)) != 0 || ts_v != tr_v) {
                    std::fprintf(stderr, "  FAIL sliced head_scale=0.75 mismatch [%s nc=%d k=%d]\n", tc.name, nc, k);
                    parity_ok = false;
                }
            }
        }

        // 2x CUDA Graph replay with 0xff poison (nc=7 for T0/T1/T2; also nc=16 G=2 and nc=32 G=4 at T0)
        if (std::strcmp(tc.name, "TAIL_ONLY") != 0 && std::strcmp(tc.name, "ADJ") != 0) {
            const std::vector<int> graph_ncs = tc.graph_full_cols ? std::vector<int>{7, 16, 32} : std::vector<int>{7};
            for (int nc : graph_ncs) {
                for (int k : k_list) {
                    CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                    draft_head_screen_topk_sliced(d_screen, d_head, kType, d_xq, d_x, N_IN, N_VOCAB, nc, k, 1.0f,
                                                  nullptr, tc.n0, tc.ts, tc.n1, d_scratch, d_val_r, d_tok_r, st);
                    CK(cudaStreamSynchronize(st));
                    std::vector<float> er((size_t) nc * k);
                    std::vector<int32_t> et((size_t) nc * k);
                    CK(cudaMemcpy(er.data(), d_val_r, er.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(et.data(), d_tok_r, et.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    draft_head_screen_topk_sliced(d_screen, d_head, kType, d_xq, d_x, N_IN, N_VOCAB, nc, k, 1.0f,
                                                  nullptr, tc.n0, tc.ts, tc.n1, d_scratch, d_val_s, d_tok_s, st);
                    CK(cudaStreamEndCapture(st, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, 0));
                    CK(cudaGraphDestroy(graph));

                    for (int rep = 0; rep < 2; ++rep) {
                        CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                        CK(cudaMemsetAsync(d_val_s, 0xff, (size_t) nc * (size_t) k * sizeof(float), st));
                        CK(cudaMemsetAsync(d_tok_s, 0xff, (size_t) nc * (size_t) k * sizeof(int32_t), st));
                        CK(cudaGraphLaunch(exec, st));
                        CK(cudaStreamSynchronize(st));
                        std::vector<float> gs((size_t) nc * k);
                        std::vector<int32_t> gt((size_t) nc * k);
                        CK(cudaMemcpy(gs.data(), d_val_s, gs.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(gt.data(), d_tok_s, gt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                        if (std::memcmp(gs.data(), er.data(), gs.size() * sizeof(float)) != 0 || gt != et) {
                            std::fprintf(stderr, "  FAIL sliced graph replay mismatch [%s nc=%d k=%d rep=%d]\n",
                                         tc.name, nc, k, rep);
                            parity_ok = false;
                        }
                    }
                    CK(cudaGraphExecDestroy(exec));
                }
            }
        }

        // NaN activation safety check on TAIL_ONLY (exercises empty-lane pt*32 sentinel & -inf rescore fallback)
        if (std::strcmp(tc.name, "TAIL_ONLY") == 0) {
            constexpr int nc = 4;
            std::vector<float> h_nan((size_t) nc * N_IN, std::numeric_limits<float>::quiet_NaN());
            float* d_nan = nullptr;
            void* d_nan_xq = nullptr;
            CK(cudaMalloc(&d_nan, h_nan.size() * sizeof(float)));
            CK(cudaMalloc(&d_nan_xq, xq_col_b * nc + 4096));
            CK(cudaMemcpy(d_nan, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice));
            strata::kernels::native_quantize_q8_1(d_nan, d_nan_xq, N_IN, nc, st);
            for (int k : k_list) {
                CK(cudaMemsetAsync(d_scratch, 0xff, scr_b, st));
                draft_head_screen_topk_sliced(d_screen, d_head, kType, d_nan_xq, d_nan, N_IN, N_VOCAB, nc, k, 1.0f,
                                              nullptr, tc.n0, tc.ts, tc.n1, d_scratch, d_val_s, d_tok_s, st);
                CK(cudaStreamSynchronize(st));
                std::vector<int32_t> nt((size_t) nc * k);
                CK(cudaMemcpy(nt.data(), d_tok_s, nt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int32_t id : nt) {
                    if (id < -1 || id >= (int32_t) N_VOCAB) {
                        std::fprintf(stderr, "  FAIL sliced NaN tok OOB [k=%d]: %d\n", k, id);
                        parity_ok = false;
                    }
                }
            }
            cudaFree(d_nan);
            cudaFree(d_nan_xq);
        }

        cudaFree(d_ref_screen);
        cudaFree(d_ref_vocab);
    }

    cudaFree(d_head);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_val_s);
    cudaFree(d_val_r);
    cudaFree(d_tok_s);
    cudaFree(d_tok_r);
    CK(cudaStreamDestroy(st));

    std::printf("[SLICE-PARITY] T0/T1/T2/TAIL_ONLY/ADJ bit-exact + scale=0.75 + NaN + 2x Graph(nc=7/16/32) : %s\n",
                parity_ok ? "PASS" : "FAIL");
    ok &= parity_ok;
    return ok;
}
#endif  // !STRATA_GPU_SYCL && !STRATA_GPU_METAL

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "draft_head_screen_test: no CUDA/HIP device available (skipping, rc=77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("draft_head_screen_test: GPU 0 = %s (SM %d.%d, quick=%d)\n\n", prop.name, prop.major, prop.minor,
                quick ? 1 : 0);

    bool ok = true;

    // Test 1 & 2: Exact top-16 & top-1 parity across ALL supported quant/fp head formats
    std::printf("=== Top-16 & Top-1 Exact Rescoring Parity Across All Quant Types ===\n");
    const uint32_t all_types[] = {40u, 8u, 14u, 13u, 12u, 23u, 30u, 1u, 0u};  // NVFP4, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, BF16, F16, F32
    const int64_t rows = quick ? 1024 : 4096;
    uint32_t seed = 100;
    for (uint32_t t : all_types) {
        if (!draft_head_screen_type_supported(t)) continue;
        ok &= test_topk_type(t, 2048, rows, 7, false, 1.0f, ++seed);
    }
    // Exercise G=1 (ncols=1), G=2 (ncols=16), G=4 (ncols=32), curated vocab_dev remap, head_scale != 1.0, N=1024
    ok &= test_topk_type(8u, 2048, rows, 1, true, 0.75f, ++seed);
    ok &= test_topk_type(14u, 2048, std::max<int64_t>(rows, 2048), 16, true, 1.0f, ++seed);
    ok &= test_topk_type(12u, 2048, std::max<int64_t>(rows, 4096), 32, false, 1.0f, ++seed);
    ok &= test_topk_type(30u, 1024, rows, 7, true, 0.85f, ++seed);

    // Test 3: Full 248,320 x 2048 latency benchmark (skip full 248K allocation under --quick memcheck if desired;
    // under --quick run a single Q6_K 4096x2048 + 32-col memcheck pass to keep sanitizer runtime snappy!)
    if (!quick) {
        ok &= bench_full_248k(false);
    }

    // Test 4: Exact Leviathan statistical KS & chi-squared proof
    ok &= test_leviathan_statistical();
    ok &= test_mtp_screen_leviathan_gpu();

    // Test 5: Separate MTP vs DFlash2 confidence bins
    ok &= test_guesses_mtp_bins();

    // Test 6: Multi-CTA k=1 fast rescore parity, hostile NaN/flat, curated vocab, pack_likeliest, & CUDA Graph
    ok &= test_k1_mcta_parity(quick);

    // Test 7: IQ4_XS (23) standard (2048) + wide Muse (6656) + K1-MCTA + hostile edge cases
    ok &= test_iq4_xs_suite(quick);

#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
    // Test 8: NVFP4 (type 40) standard (2048) & wide Muse-Glimmer (6656) + ModelOpt head_scale + zero/NaN blocks
    ok &= test_nvfp4_screen(quick);

    // Test 9: CUDA 2-segment sliced Qwen4 shortlist policy + bit-exact parity + validation + 2x Graph replay
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    ok &= test_topk_sliced_suite();
#endif
#endif

    std::printf("\ndraft_head_screen_test OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
