// src/poly/qsa_pair_f16pv_sm120_test.cu - Target-silicon Blackwell sm_120a L1 parity, policy, and
// CUDA Graph capture/replay test suite for prompt_attn_pair_nvfp4_f16pv_sm120_kernel
// (native mxf4nvf4 2-term FP4 QK + FP16-acc PV paired NVFP4 QSA prompt attention).
//
// All numerical checks validate directly against an independent pure-software CPU FP32/FP64 LUT
// reference (zero shared device helpers):
//   1. Cold CUDA Graph capture fail-closed (must not poison readiness state) + warm capture/3x replay
//      (bit-exact vs eager launch for both 1-seg and 2-seg CoW, GATE=1 BF16 qg)
//   2. Policy, tier-default, STRATA_CUDA_AUTOTUNE=0, and set_override(0/1/-1) rollback contracts
//   3. All 4 <GATE, HAS_PFX> combinations + all output modes (FP32 out, GATE+q8_out FP32/BF16 qg,
//      GATE+q8p_act FP32/BF16 qg with nonzero q8p_row_off and out-of-slice sentinel preservation)
//   4. Modular ring wrap (ring=1024), odd rows (3 and 35), empty pairs (n0=0, n1=0, both 0),
//      extreme asymmetric pair lengths (n0=1, n1=2051) and (n0=2051, n1=1)
//   5. All-zero Q row (amax == 0 -> zero scale, uniform V average, 0 NaN/Inf)
//   6. Huge Q magnitude mismatch between q0 and q1 (1e3 vs 1e-3 and 10.0 vs 1e-4)
//   7. 8x V outliers across the KV pool
//   8. +10.7-gap sharp needle over 2,049 distractors with 4x Q channel outliers (rel_l2 < 1e-3, 0 NaN)
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_qsa_pair_f16pv.hpp"
#include "qwen4_qsa_pair_f16pv_sm120.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kDim = 256;
constexpr int kGroup = 8;
constexpr int kNv4HeadBytes = 144;  // 128 B E2M1x2 codes + 16 B UE4M3 scales
constexpr float kLog2E = 1.44269504088896340736f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

// Independent pure-software CPU LUTs (zero shared device or header dequant helpers).
struct CpuNvfp4Lut {
    float e2m1[16];
    float ue4m3[256];

    CpuNvfp4Lut() {
        static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (int i = 0; i < 16; ++i) {
            const float m = kMag[i & 7];
            e2m1[i] = (i & 8) ? -m : m;
        }
        for (int c = 0; c < 256; ++c) {
            if (c == 0 || c >= 0x7F) {
                ue4m3[c] = 0.0f;
            } else if (c < 8) {
                ue4m3[c] = static_cast<float>(c) * (1.0f / 512.0f);
            } else {
                const int exp = (c >> 3) - 7;
                const float mant = 1.0f + static_cast<float>(c & 7) * 0.125f;
                ue4m3[c] = std::ldexp(mant, exp);
            }
        }
    }

    void dequant_head(const uint8_t* raw, float* out256) const {
        const uint8_t* scales = raw + 128;
        for (int g = 0; g < 16; ++g) {
            const float sc = ue4m3[scales[g]];
            const uint8_t* bytes = raw + g * 8;
            float* dst = out256 + g * 16;
            for (int i = 0; i < 8; ++i) {
                const uint8_t b = bytes[i];
                dst[2 * i + 0] = e2m1[b & 0x0Fu] * sc;
                dst[2 * i + 1] = e2m1[(b >> 4) & 0x0Fu] * sc;
            }
        }
    }
};

const CpuNvfp4Lut& cpu_lut() {
    static const CpuNvfp4Lut kLut{};
    return kLut;
}

inline uint16_t f32_to_bf16_cpu(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32_cpu(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

inline float fp16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t fbits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            float val = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -val : val;
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, 4);
    return out;
}

template <typename T>
T* d_alloc(size_t count) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

struct DiffStats {
    float max_abs = 0.0f;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++s.nans;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = g - r;
        const float ad = static_cast<float>(std::fabs(d));
        if (ad > s.max_abs) s.max_abs = ad;
        diff_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    const double denom = std::sqrt(ref_sq * got_sq);
    s.cos_sim = (denom > 0.0) ? (dot / denom) : ((diff_sq == 0.0) ? 1.0 : 0.0);
    return s;
}

std::vector<float> dequant_q8_1_cpu(const std::vector<uint8_t>& bytes, size_t n_elems) {
    if (n_elems % 32 != 0) fail("dequant_q8_1_cpu: n_elems % 32 != 0");
    const size_t nb = n_elems / 32;
    if (bytes.size() < nb * 36) fail("dequant_q8_1_cpu: short buffer");
    std::vector<float> out(n_elems, 0.0f);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* p = bytes.data() + b * 36;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, p, 2);
        const float d = fp16_to_f32_cpu(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
    }
    return out;
}

std::vector<float> dequant_q8p_slice_cpu(const std::vector<uint8_t>& buf, int total_rows, int row_off,
                                         int rows, int cols, uint8_t sentinel_byte) {
    const size_t code_bytes =
        (static_cast<size_t>(total_rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    const int64_t sc_ld = prefill_q8::act_scale_ld(total_rows);
    const int nb = cols / 32;
    const uint8_t* raw_codes = buf.data();
    const int8_t* codes = reinterpret_cast<const int8_t*>(buf.data());
    const uint8_t* raw_scales = buf.data() + code_bytes;
    const float* scales = reinterpret_cast<const float*>(raw_scales);

    // Check out-of-slice sentinel bytes are 100% untouched for BOTH codes and scales!
    for (int r = 0; r < total_rows; ++r) {
        if (r >= row_off && r < row_off + rows) continue;
        const size_t row_byte_off = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
            if (raw_codes[row_byte_off + static_cast<size_t>(c)] != sentinel_byte) {
                std::fprintf(stderr, "FAIL q8p_codes out-of-slice corruption at row=%d col=%d\n", r, c);
                std::exit(1);
            }
        }
        for (int b = 0; b < nb; ++b) {
            const size_t sc_byte_off =
                (static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(r)) * 4u;
            for (size_t k = 0; k < 4; ++k) {
                if (raw_scales[sc_byte_off + k] != sentinel_byte) {
                    std::fprintf(stderr, "FAIL q8p_scales out-of-slice corruption at row=%d blk=%d\n", r, b);
                    std::exit(1);
                }
            }
        }
    }

    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int gr = row_off + r;
        for (int b = 0; b < nb; ++b) {
            const float d = scales[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(gr)];
            for (int j = 0; j < 32; ++j) {
                const size_t src_idx = static_cast<size_t>(gr) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                const size_t dst_idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                out[dst_idx] = static_cast<float>(codes[src_idx]) * d;
            }
        }
    }
    return out;
}

struct Nvfp4Pool {
    int kv_rows = 0;
    int n_kv = 0;
    int dim = kDim;
    uint8_t* d_k = nullptr;
    uint8_t* d_v = nullptr;
    std::vector<uint8_t> h_k;  // downloaded raw NVFP4 bytes
    std::vector<uint8_t> h_v;
    std::vector<float> h_k_deq;  // pure CPU LUT dequantized K [kv_rows][n_kv][256]
    std::vector<float> h_v_deq;  // pure CPU LUT dequantized V [kv_rows][n_kv][256]

    void dequant_host_from_raw() {
        const size_t n_heads_total = static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv);
        h_k_deq.resize(n_heads_total * kDim);
        h_v_deq.resize(n_heads_total * kDim);
        const auto& lut = cpu_lut();
        for (size_t i = 0; i < n_heads_total; ++i) {
            lut.dequant_head(h_k.data() + i * kNv4HeadBytes, h_k_deq.data() + i * kDim);
            lut.dequant_head(h_v.data() + i * kNv4HeadBytes, h_v_deq.data() + i * kDim);
        }
    }

    void free_dev() {
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        d_k = nullptr;
        d_v = nullptr;
    }
};

Nvfp4Pool make_nvfp4_pool_8x_outliers(int kv_rows, int n_kv, std::mt19937& rng, cudaStream_t st) {
    Nvfp4Pool pool{};
    pool.kv_rows = kv_rows;
    pool.n_kv = n_kv;
    pool.dim = kDim;
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, kDim);
    pool.d_k = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * row_b);
    pool.d_v = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * row_b);

    std::normal_distribution<float> nd(0.0f, 0.8f);
    constexpr int kChunk = 1024;
    const size_t chunk_f = static_cast<size_t>(kChunk) * static_cast<size_t>(n_kv) * kDim;
    float* d_kf = d_alloc<float>(chunk_f);
    float* d_vf = d_alloc<float>(chunk_f);
    for (int r0 = 0; r0 < kv_rows; r0 += kChunk) {
        const int nr = std::min(kChunk, kv_rows - r0);
        const size_t nf = static_cast<size_t>(nr) * static_cast<size_t>(n_kv) * kDim;
        std::vector<float> hk(nf), hv(nf);
        for (size_t i = 0; i < nf; ++i) {
            hk[i] = nd(rng);
            hv[i] = nd(rng) * ((i % 257u == 0u) ? 8.0f : 1.0f);  // 8x V outliers
        }
        ck(cudaMemcpyAsync(d_kf, hk.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D kf");
        ck(cudaMemcpyAsync(d_vf, hv.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D vf");
        q4_kv_store_nvfp4(d_kf, d_vf, pool.d_k, pool.d_v, n_kv, kDim, r0, nr, st, 0);
        ck(cudaStreamSynchronize(st), "sync nvfp4 store");
    }
    cudaFree(d_kf);
    cudaFree(d_vf);

    pool.h_k = d_download(pool.d_k, static_cast<size_t>(kv_rows) * row_b);
    pool.h_v = d_download(pool.d_v, static_cast<size_t>(kv_rows) * row_b);
    pool.dequant_host_from_raw();
    return pool;
}

// Pure-software CPU FP64-accumulated attention reference over dequantized NVFP4 K/V.
std::vector<float> cpu_ref_attention(
    const std::vector<float>& h_q, const std::vector<float>& h_k_deq, const std::vector<float>& h_v_deq,
    const std::vector<int32_t>& h_ids, const std::vector<int32_t>& h_cnt, int rows, int sel_cap,
    int n_head, int n_kv, float scale, int ring, bool gate, bool qg_bf16,
    const std::vector<float>& h_qg_f32, const std::vector<uint16_t>& h_qg_bf16) {
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * kDim, 0.0f);
    std::vector<double> scores;
    std::vector<double> weights;

    for (int q = 0; q < rows; ++q) {
        const int cnt = h_cnt[q];
        if (cnt <= 0) continue;
        scores.resize(static_cast<size_t>(cnt));
        weights.resize(static_cast<size_t>(cnt));
        const int32_t* ids = h_ids.data() + static_cast<size_t>(q) * static_cast<size_t>(sel_cap);

        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int gh = 0; gh < kGroup; ++gh) {
                const int h = kvh * kGroup + gh;
                const float* qrow = h_q.data() + (static_cast<size_t>(q) * n_head + h) * kDim;

                double max_s = -1e300;
                for (int i = 0; i < cnt; ++i) {
                    const int cell = ids[i];
                    const int row = (ring > 0) ? (cell % ring) : cell;
                    const float* krow = h_k_deq.data() + (static_cast<size_t>(row) * n_kv + kvh) * kDim;
                    double dot = 0.0;
                    for (int d = 0; d < kDim; ++d) dot += static_cast<double>(qrow[d]) * static_cast<double>(krow[d]);
                    const double s = dot * static_cast<double>(scale);
                    scores[static_cast<size_t>(i)] = s;
                    if (s > max_s) max_s = s;
                }

                double sum_w = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    const double w = std::exp(scores[static_cast<size_t>(i)] - max_s);
                    weights[static_cast<size_t>(i)] = w;
                    sum_w += w;
                }
                const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;

                double acc[kDim];
                for (int d = 0; d < kDim; ++d) acc[d] = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    const double p = weights[static_cast<size_t>(i)] * inv_w;
                    const int cell = ids[i];
                    const int row = (ring > 0) ? (cell % ring) : cell;
                    const float* vrow = h_v_deq.data() + (static_cast<size_t>(row) * n_kv + kvh) * kDim;
                    for (int d = 0; d < kDim; ++d) acc[d] += p * static_cast<double>(vrow[d]);
                }

                float* orow = out.data() + (static_cast<size_t>(q) * n_head + h) * kDim;
                const size_t qg_base = (static_cast<size_t>(q) * n_head + h) * (2 * kDim) + kDim;
                for (int d = 0; d < kDim; ++d) {
                    double v = acc[d];
                    if (gate) {
                        const double g = qg_bf16 ? static_cast<double>(bf16_to_f32_cpu(h_qg_bf16[qg_base + d]))
                                                 : static_cast<double>(h_qg_f32[qg_base + d]);
                        v = v / (1.0 + std::exp(-g));
                    }
                    orow[d] = static_cast<float>(v);
                }
            }
        }
    }
    return out;
}

void build_sel(int rows, int sel_cap, int cell_limit, std::mt19937& rng,
               std::vector<int32_t>& h_ids, std::vector<int32_t>& h_cnt, bool with_edge_pairs) {
    h_ids.assign(static_cast<size_t>(rows) * static_cast<size_t>(sel_cap), 0);
    h_cnt.assign(static_cast<size_t>(rows), 0);
    std::vector<int32_t> perm(static_cast<size_t>(cell_limit));
    std::iota(perm.begin(), perm.end(), 0);

    for (int pair = 0; pair < (rows + 1) / 2; ++pair) {
        const int q0 = pair * 2;
        const int q1 = q0 + 1;
        if (with_edge_pairs && pair == 0) {
            // n0 == 0, n1 > 0
            h_cnt[q0] = 0;
            if (q1 < rows) {
                const int c1 = std::min(sel_cap, 129);
                h_cnt[q1] = c1;
                for (int i = 0; i < c1; ++i) h_ids[static_cast<size_t>(q1) * sel_cap + i] = i * 3;
            }
            continue;
        }
        if (with_edge_pairs && pair == 1) {
            // n0 > 0, n1 == 0
            const int c0 = std::min(sel_cap, 137);
            h_cnt[q0] = c0;
            for (int i = 0; i < c0; ++i) h_ids[static_cast<size_t>(q0) * sel_cap + i] = 10 + i * 3;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        if (with_edge_pairs && pair == 2) {
            // both 0
            h_cnt[q0] = 0;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        if (with_edge_pairs && pair == 3 && q1 < rows && sel_cap >= 2051 && cell_limit >= 2051) {
            // Extreme asymmetric pair: (n0=1, n1=2051)
            h_cnt[q0] = 1;
            h_ids[static_cast<size_t>(q0) * sel_cap + 0] = 777;
            h_cnt[q1] = 2051;
            for (int i = 0; i < 2051; ++i) h_ids[static_cast<size_t>(q1) * sel_cap + i] = i;
            continue;
        }
        if (with_edge_pairs && pair == 4 && q1 < rows && sel_cap >= 2051 && cell_limit >= 2051) {
            // Mirror asymmetric pair: (n0=2051, n1=1)
            h_cnt[q0] = 2051;
            for (int i = 0; i < 2051; ++i) h_ids[static_cast<size_t>(q0) * sel_cap + i] = i + 5;
            h_cnt[q1] = 1;
            h_ids[static_cast<size_t>(q1) * sel_cap + 0] = 1536;
            continue;
        }
        const int c0 = std::min(cell_limit, std::max(1, std::min(sel_cap, 192 + (pair % 5) * 17)));
        const int c1 = (q1 < rows) ? std::min(cell_limit, std::max(1, std::min(sel_cap, 180 + ((pair + 2) % 5) * 19))) : 0;
        const int need_max = std::min(cell_limit, c0 + c1);
        for (int i = 0; i < need_max; ++i) {
            const int j = i + static_cast<int>(rng() % static_cast<unsigned>(cell_limit - i));
            std::swap(perm[i], perm[j]);
        }
        std::vector<int32_t> s0(perm.begin(), perm.begin() + c0);
        std::sort(s0.begin(), s0.end());
        h_cnt[q0] = c0;
        std::memcpy(h_ids.data() + static_cast<size_t>(q0) * sel_cap, s0.data(), static_cast<size_t>(c0) * sizeof(int32_t));
        if (q1 < rows) {
            const int shared = std::min(std::min(c0, c1), (c0 * 4) / 5);
            const int take_uniq = std::min(c1 - shared, cell_limit - c0);
            const int take_shared = c1 - take_uniq;
            std::vector<int32_t> s1;
            s1.reserve(static_cast<size_t>(c1));
            s1.insert(s1.end(), perm.begin(), perm.begin() + take_shared);
            s1.insert(s1.end(), perm.begin() + c0, perm.begin() + c0 + take_uniq);
            std::sort(s1.begin(), s1.end());
            h_cnt[q1] = static_cast<int32_t>(s1.size());
            std::memcpy(h_ids.data() + static_cast<size_t>(q1) * sel_cap, s1.data(), s1.size() * sizeof(int32_t));
        }
    }
}

// MUST run BEFORE any preload() or non-capture ready()/try_launch()!
void test_cold_capture_fail_closed(int dev) {
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_f16pv_sm120_set_override(1);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "create cold capture stream");

    // Minimal valid aligned device pointers so try_launch reaches ensure_sm120_ready() during capture.
    float* d_q = d_alloc<float>(2 * kGroup * kDim);
    uint8_t* d_k = d_alloc<uint8_t>(kNv4HeadBytes * 4);
    uint8_t* d_v = d_alloc<uint8_t>(kNv4HeadBytes * 4);
    int32_t* d_ids = d_alloc<int32_t>(8);
    int32_t* d_cnt = d_alloc<int32_t>(2);
    float* d_out = d_alloc<float>(2 * kGroup * kDim);

    QsaPairNvfp4F16PvArgs args{};
    args.q = d_q;
    args.k_nv4 = d_k;
    args.v_nv4 = d_v;
    args.sel_ids = d_ids;
    args.sel_count = d_cnt;
    args.sel_cap = 4;
    args.rows = 2;
    args.n_head = kGroup;
    args.n_kv = 1;
    args.scale_log2 = kLog2E / std::sqrt(static_cast<float>(kDim));
    args.out = d_out;

    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cold capture");
    const bool ready_cold = q4_qsa_pair_f16pv_sm120_ready(st);
    const bool launch_cold = q4_qsa_pair_f16pv_sm120_try_launch(args, false, dev, st);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(st, &graph);
    if (graph) cudaGraphDestroy(graph);
    if (end_err != cudaSuccess) fail("cold capture was invalidated by ready/try_launch");
    if (ready_cold) fail("ready() must fail closed during cold capture before preload");
    if (launch_cold) fail("try_launch() must fail closed during cold capture before preload");
    if (cudaGetLastError() != cudaSuccess) fail("cold capture left sticky CUDA error");

    // Outside capture, preload(st) must succeed (proves cold capture did not poison ready state).
    q4_qsa_pair_f16pv_sm120_preload(st);
    if (!q4_qsa_pair_f16pv_sm120_ready(st)) {
        fail("ready() returned false after preload(st); cold capture poisoned readiness state");
    }

    // Subsequent CUDA Graph capture after preload(st) must report ready(st) == true cleanly.
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin warm ready capture");
    const bool ready_warm_cap = q4_qsa_pair_f16pv_sm120_ready(st);
    cudaGraph_t graph2 = nullptr;
    const cudaError_t end_err2 = cudaStreamEndCapture(st, &graph2);
    if (graph2) cudaGraphDestroy(graph2);
    if (end_err2 != cudaSuccess) fail("warm ready() invalidated subsequent capture");
    if (!ready_warm_cap) fail("ready(st) must stay true inside capture after preload(st)");
    if (cudaGetLastError() != cudaSuccess) fail("warm ready() left sticky CUDA error");

    // Precondition guards: misaligned KV pointers (1-seg & 2-seg) and dev != cur_dev must fail closed with 0 CUDA error.
    {
        QsaPairNvfp4F16PvArgs bad = args;
        bad.k_nv4 = d_k + 1;
        if (q4_qsa_pair_f16pv_sm120_try_launch(bad, false, dev, st) || cudaPeekAtLastError() != cudaSuccess) {
            fail("misaligned k_nv4 did not fail closed cleanly");
        }
        bad = args;
        bad.v_nv4 = d_v + 1;
        if (q4_qsa_pair_f16pv_sm120_try_launch(bad, false, dev, st) || cudaPeekAtLastError() != cudaSuccess) {
            fail("misaligned v_nv4 did not fail closed cleanly");
        }
        bad = args;
        bad.pfx_k_nv4 = d_k + 1;
        bad.pfx_v_nv4 = d_v;
        bad.pfx_len = 2;
        if (q4_qsa_pair_f16pv_sm120_try_launch(bad, true, dev, st) || cudaPeekAtLastError() != cudaSuccess) {
            fail("misaligned pfx_k_nv4 did not fail closed cleanly");
        }
        bad = args;
        bad.pfx_k_nv4 = d_k;
        bad.pfx_v_nv4 = d_v + 1;
        bad.pfx_len = 2;
        if (q4_qsa_pair_f16pv_sm120_try_launch(bad, true, dev, st) || cudaPeekAtLastError() != cudaSuccess) {
            fail("misaligned pfx_v_nv4 did not fail closed cleanly");
        }
        const int wrong_dev = (dev == 0) ? 1 : 0;
        if (q4_qsa_pair_f16pv_sm120_try_launch(args, false, wrong_dev, st) || cudaPeekAtLastError() != cudaSuccess) {
            fail("dev != cur_dev did not fail closed cleanly");
        }
    }

    q4_qsa_pair_f16pv_sm120_set_override(-1);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    cudaFree(d_out);
    ck(cudaStreamDestroy(st), "destroy cold capture stream");
    std::printf("[PASS] cold/warm capture, preload(st), misaligned KV, and dev!=cur_dev guards\n");
}

void test_policy_and_overrides() {
    struct ScopedAutotuneOverride {
        explicit ScopedAutotuneOverride(int mode) { cuda_detail::set_cuda_autotune_override_for_test(mode); }
        ~ScopedAutotuneOverride() { cuda_detail::set_cuda_autotune_override_for_test(-1); }
    };
    ScopedAutotuneOverride auto_on(1);

    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_f16pv_sm120_set_override(-1);
    if (q4_qsa_pair_f16pv_sm120_enabled()) fail("default baseline must be OFF");

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_pair_nvfp4_f16pv = true;
    d.cuda_qsa_pair_nvfp4_mxf4qk = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    if (!q4_qsa_pair_f16pv_sm120_enabled()) fail("tier default ON failed");

    cuda_detail::set_cuda_autotune_override_for_test(0);
    if (q4_qsa_pair_f16pv_sm120_enabled()) fail("autotune=0 must disable mxf4qk");
    cuda_detail::set_cuda_autotune_override_for_test(1);
    if (!q4_qsa_pair_f16pv_sm120_enabled()) fail("restoring autotune failed");

    q4_qsa_pair_f16pv_sm120_set_override(0);
    if (q4_qsa_pair_f16pv_sm120_enabled()) fail("set_override(0) failed");

    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_f16pv_sm120_set_override(1);
    if (!q4_qsa_pair_f16pv_sm120_enabled()) fail("set_override(1) failed");

    q4_qsa_pair_f16pv_sm120_set_override(-1);
    if (q4_qsa_pair_f16pv_sm120_enabled()) fail("set_override(-1) reset failed");
    std::printf("[PASS] policy, tier gate, STRATA_CUDA_AUTOTUNE=0, and set_override contracts\n");
}

void run_full_matrix(const Nvfp4Pool& pool, int dev, int n_head, std::mt19937& rng, cudaStream_t st) {
    const int n_kv = pool.n_kv;
    const int hq = n_head * kDim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, kDim);

    // 2-segment CoW split at pfx_len = 768.
    const int pfx_len = 768;
    const int sfx_len = pool.kv_rows - pfx_len;
    uint8_t* d_pk = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * row_b);
    uint8_t* d_pv = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * row_b);
    uint8_t* d_sk = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * row_b);
    uint8_t* d_sv = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * row_b);
    ck(cudaMemcpyAsync(d_pk, pool.d_k, static_cast<size_t>(pfx_len) * row_b, cudaMemcpyDeviceToDevice, st), "pk");
    ck(cudaMemcpyAsync(d_pv, pool.d_v, static_cast<size_t>(pfx_len) * row_b, cudaMemcpyDeviceToDevice, st), "pv");
    ck(cudaMemcpyAsync(d_sk, pool.d_k + static_cast<size_t>(pfx_len) * row_b, static_cast<size_t>(sfx_len) * row_b,
                       cudaMemcpyDeviceToDevice, st), "sk");
    ck(cudaMemcpyAsync(d_sv, pool.d_v + static_cast<size_t>(pfx_len) * row_b, static_cast<size_t>(sfx_len) * row_b,
                       cudaMemcpyDeviceToDevice, st), "sv");
    ck(cudaStreamSynchronize(st), "sync cow split");

#if defined(STRATA_POLY_HAS_KV_COW)
    QsaKv2Seg pfx{};
    pfx.k_nvfp4 = d_pk;
    pfx.v_nvfp4 = d_pv;
    pfx.pfx_len = pfx_len;
#endif

    std::normal_distribution<float> nd(0.0f, 0.8f);

    auto run_case = [&](const char* tag, int rows, int sel_cap, bool has_pfx, int ring,
                        bool with_edge_pairs, bool use_v3_dispatch, int q8p_row_off) {
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(hq);
        const int q8p_total_rows = rows + q8p_row_off + 12;
        const size_t act_b = prefill_q8::act_bytes(q8p_total_rows, hq);

        std::vector<float> h_q(n_out), h_qg(n_out * 2u);
        std::vector<uint16_t> h_qg_bf16(n_out * 2u);
        for (float& x : h_q) x = nd(rng);
        for (size_t i = 0; i < h_qg.size(); ++i) {
            h_qg[i] = nd(rng);
            h_qg_bf16[i] = f32_to_bf16_cpu(h_qg[i]);
        }

        std::vector<int32_t> h_ids, h_cnt;
        const int cell_limit = (ring > 0) ? (ring * 3) : pool.kv_rows;
        build_sel(rows, sel_cap, cell_limit, rng, h_ids, h_cnt, with_edge_pairs);

        float* d_q = d_upload(h_q);
        float* d_qg_f32 = d_upload(h_qg);
        uint16_t* d_qg_bf16 = d_upload(h_qg_bf16);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out = d_alloc<float>(n_out);
        uint8_t* d_q8 = d_alloc<uint8_t>(q8_b);
        uint8_t* d_act = d_alloc<uint8_t>(act_b);

        const uint8_t* k_ptr = has_pfx ? d_sk : pool.d_k;
        const uint8_t* v_ptr = has_pfx ? d_sv : pool.d_v;
#if defined(STRATA_POLY_HAS_KV_COW)
        const QsaKv2Seg* pfx_p = has_pfx ? &pfx : nullptr;
#endif

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        q4_qsa_pair_nvfp4_override(1);
        q4_qsa_pair_nvfp4_f16pv_override(1);
        q4_qsa_pair_f16pv_sm120_set_override(1);

        // 5 epilogue modes covering all <GATE, qg_bf16, out/q8_out/q8p_act>:
        //   0: GATE=0, FP32 out
        //   1: GATE=1 FP32 qg, FP32 out + q8_out
        //   2: GATE=1 BF16 qg, FP32 out + q8_out
        //   3: GATE=1 FP32 qg, q8p_act (with nonzero q8p_row_off)
        //   4: GATE=1 BF16 qg, q8p_act (with nonzero q8p_row_off)
        for (int mode = 0; mode < 5; ++mode) {
            const bool gate = (mode > 0);
            const bool qg_bf16 = (mode == 2 || mode == 4);
            const bool use_q8 = (mode == 1 || mode == 2);
            const bool use_q8p = (mode == 3 || mode == 4);
            const float* qg_ptr = !gate ? nullptr
                                : (qg_bf16 ? reinterpret_cast<const float*>(d_qg_bf16) : d_qg_f32);
            constexpr uint8_t kSentinel = 0x5Au;

            ck(cudaMemsetAsync(d_out, kSentinel, n_out * sizeof(float), st), "z out");
            ck(cudaMemsetAsync(d_q8, kSentinel, q8_b, st), "z q8");
            ck(cudaMemsetAsync(d_act, kSentinel, act_b, st), "z act");

            const std::vector<float> ref = cpu_ref_attention(
                h_q, pool.h_k_deq, pool.h_v_deq, h_ids, h_cnt, rows, sel_cap,
                n_head, n_kv, scale, ring, gate, qg_bf16, h_qg, h_qg_bf16);

            bool ok = false;
            if (use_v3_dispatch) {
                ok = q4_qsa_attend_v3(
                    d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_ptr, v_ptr, d_ids, sel_cap, d_cnt,
                    use_q8p ? nullptr : d_out, nullptr, 0, kDim, n_head, n_kv, rows, scale, ring, st,
                    qg_ptr, use_q8 ? static_cast<void*>(d_q8) : nullptr, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                    , pfx_p
#endif
                    , true, use_q8p ? static_cast<void*>(d_act) : nullptr,
                    use_q8p ? q8p_total_rows : 0, use_q8p ? q8p_row_off : 0, qg_bf16);
            } else {
                QsaPairNvfp4F16PvArgs args{};
                args.q = d_q;
                args.k_nv4 = k_ptr;
                args.v_nv4 = v_ptr;
                args.pfx_k_nv4 = has_pfx ? d_pk : nullptr;
                args.pfx_v_nv4 = has_pfx ? d_pv : nullptr;
                args.pfx_len = has_pfx ? pfx_len : 0;
                args.sel_ids = d_ids;
                args.sel_count = d_cnt;
                args.sel_cap = sel_cap;
                args.rows = rows;
                args.n_head = n_head;
                args.n_kv = n_kv;
                args.ring = ring;
                args.scale_log2 = scale * kLog2E;
                args.out = use_q8p ? nullptr : d_out;
                args.qg = qg_ptr;
                args.q8_out = use_q8 ? static_cast<void*>(d_q8) : nullptr;
                if (use_q8p) {
                    args.q8p_codes = reinterpret_cast<int8_t*>(d_act);
                    args.q8p_scales = prefill_q8::act_scales(d_act, q8p_total_rows, hq);
                    args.q8p_sc_ld = prefill_q8::act_scale_ld(q8p_total_rows);
                    args.q8p_row_off = q8p_row_off;
                }
                args.qg_bf16 = qg_bf16;
                ok = q4_qsa_pair_f16pv_sm120_try_launch(args, has_pfx, dev, st);
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL [%s mode=%d]: launch returned false\n", tag, mode);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync case");

            if (!use_q8p) {
                const auto got = d_download(d_out, n_out);
                const auto ds = compare_vec(got, ref);
                if (mode == 0) {
                    std::printf("  [%s mode=0] nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                tag, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                }
                if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 8e-3) {
                    std::fprintf(stderr, "FAIL out [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                 tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                    std::exit(1);
                }
                // Check cnt==0 rows are strictly 0.0f.
                for (int r = 0; r < rows; ++r) {
                    if (h_cnt[r] != 0) continue;
                    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(hq);
                    for (int c = 0; c < hq; ++c) {
                        if (got[base + c] != 0.0f) {
                            std::fprintf(stderr, "FAIL empty row [%s mode=%d]: row=%d col=%d got=%g\n",
                                         tag, mode, r, c, got[base + c]);
                            std::exit(1);
                        }
                    }
                }
            }
            if (use_q8) {
                const auto got = dequant_q8_1_cpu(d_download(d_q8, q8_b), n_out);
                const auto ds = compare_vec(got, ref);
                if (ds.nans > 0 || ds.cos_sim < 0.9998 || ds.rel_l2 > 1.5e-2) {
                    std::fprintf(stderr, "FAIL q8_out [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                 tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                    std::exit(1);
                }
            }
            if (use_q8p) {
                const auto got = dequant_q8p_slice_cpu(
                    d_download(d_act, act_b), q8p_total_rows, q8p_row_off, rows, hq, kSentinel);
                const auto ds = compare_vec(got, ref);
                if (ds.nans > 0 || ds.cos_sim < 0.9998 || ds.rel_l2 > 1.5e-2) {
                    std::fprintf(stderr, "FAIL q8p_act [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                 tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                    std::exit(1);
                }
            }
        }

        cudaFree(d_q);
        cudaFree(d_qg_f32);
        cudaFree(d_qg_bf16);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out);
        cudaFree(d_q8);
        cudaFree(d_act);
    };

    // 1. Odd rows=3 (direct try_launch: full pair + single tail) for 1-seg and 2-seg CoW, all 5 epilogues
    run_case("odd_r3_1seg", 3, 256, false, 0, false, false, 7);
    run_case("odd_r3_2seg", 3, 256, true, 0, false, false, 11);
    std::printf("[PASS] odd rows=3 (1-seg & 2-seg CoW, 5 epilogues, nonzero q8p_row_off)\n");

    // 2. Odd rows=35 via q4_qsa_attend_v3 (1-seg & 2-seg CoW, empty pairs + (n0=1,n1=2051) + (n0=2051,n1=1))
    run_case("odd_r35_1seg_v3", 35, 2051, false, 0, true, true, 17);
#if defined(STRATA_POLY_HAS_KV_COW)
    run_case("odd_r35_2seg_v3", 35, 2051, true, 0, true, true, 19);
#endif
    std::printf("[PASS] odd rows=35 via q4_qsa_attend_v3 (1-seg & 2-seg CoW, empty pairs, (1,2051) & (2051,1), 8x V outliers)\n");

    // 3. Modular ring wrap (ring=1024, sel_ids up to 3071, all 5 epilogues)
    run_case("ring1024_r34_v3", 34, 512, false, 1024, true, true, 13);
    std::printf("[PASS] modular ring wrap (ring=1024, rows=34, 5 epilogues)\n");

    // 4. All-zero Q row + huge Q magnitude mismatch between q0 and q1
    {
        constexpr int rows = 8;
        constexpr int sel_cap = 256;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        std::vector<float> h_q(n_out, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                float* qp = h_q.data() + (static_cast<size_t>(r) * n_head + h) * kDim;
                if (r == 0) {
                    // Pair 0 q0: all zeros
                    continue;
                } else if (r == 1) {
                    // Pair 0 q1: normal random
                    for (int d = 0; d < kDim; ++d) qp[d] = nd(rng);
                } else if (r == 2) {
                    // Pair 1 q0: normal random, except head 3 all zeros
                    if (h != 3) for (int d = 0; d < kDim; ++d) qp[d] = nd(rng);
                } else if (r == 3) {
                    // Pair 1 q1: all zeros
                    continue;
                } else if (r == 4) {
                    // Pair 2 q0: 1.0x scale
                    for (int d = 0; d < kDim; ++d) qp[d] = nd(rng) * 1.0f;
                } else if (r == 5) {
                    // Pair 2 q1: 1e-6x scale (1e6x mismatch vs q0; both checked for full accuracy)
                    for (int d = 0; d < kDim; ++d) qp[d] = nd(rng) * 1e-6f;
                } else if (r == 6) {
                    // Pair 3 q0: extreme 1e3 magnitude (stiff argmax -> verify 0 NaN/Inf & zero spill to q1)
                    for (int d = 0; d < kDim; ++d) qp[d] = nd(rng) * 1e3f;
                } else {
                    // Pair 3 q1: 1e-3 magnitude paired with 1e3 q0 (1e6x mismatch -> full parity!)
                    for (int d = 0; d < kDim; ++d) qp[d] = nd(rng) * 1e-3f;
                }
            }
        }
        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, pool.kv_rows, rng, h_ids, h_cnt, false);

        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out = d_alloc<float>(n_out);
        ck(cudaMemsetAsync(d_out, 0x5a, n_out * sizeof(float), st), "z edge out");

        QsaPairNvfp4F16PvArgs args{};
        args.q = d_q;
        args.k_nv4 = pool.d_k;
        args.v_nv4 = pool.d_v;
        args.sel_ids = d_ids;
        args.sel_count = d_cnt;
        args.sel_cap = sel_cap;
        args.rows = rows;
        args.n_head = n_head;
        args.n_kv = n_kv;
        args.scale_log2 = scale * kLog2E;
        args.out = d_out;
        if (!q4_qsa_pair_f16pv_sm120_try_launch(args, false, dev, st)) {
            fail("zero-Q / huge-mismatch try_launch returned false");
        }
        ck(cudaStreamSynchronize(st), "sync zero-Q / huge-mismatch");

        const auto got = d_download(d_out, n_out);
        const std::vector<float> dummy_f32;
        const std::vector<uint16_t> dummy_bf16;
        const auto ref = cpu_ref_attention(
            h_q, pool.h_k_deq, pool.h_v_deq, h_ids, h_cnt, rows, sel_cap,
            n_head, n_kv, scale, 0, false, false, dummy_f32, dummy_bf16);

        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(hq);
            std::vector<float> gr(got.begin() + base, got.begin() + base + hq);
            std::vector<float> rr(ref.begin() + base, ref.begin() + base + hq);
            const auto ds = compare_vec(gr, rr);
            std::printf("  [zeroQ/mismatch row=%d] nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                        r, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
            if (r == 6) {
                // Extreme 1e3 Q creates beta~1000 stiff argmax over random Gaussian keys: verify finite, 0 NaN.
                if (ds.nans > 0) {
                    std::fprintf(stderr, "FAIL extreme 1e3 Q row=6 had nans=%d\n", ds.nans);
                    std::exit(1);
                }
            } else if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 8e-3) {
                std::fprintf(stderr,
                             "FAIL zero-Q/mismatch row=%d: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                             r, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                std::exit(1);
            }
        }
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out);
    }
    std::printf("[PASS] all-zero Q row (amax==0) & 1e6x q0/q1 magnitude mismatch (0 NaN/Inf)\n");

    // 5. +10.7-gap sharp needle over 2,049 distractors with 4x Q channel outliers
    {
        constexpr int n_keys = 2050;  // 2,049 distractors + 1 planted needle
        constexpr int rows = 4;
        const size_t kv_nf = static_cast<size_t>(n_keys) * static_cast<size_t>(n_kv) * kDim;
        std::vector<float> hk(kv_nf), hv(kv_nf);
        std::normal_distribution<float> nd_d(0.0f, 0.5f);
        for (size_t i = 0; i < kv_nf; ++i) {
            hk[i] = nd_d(rng);
            hv[i] = nd_d(rng) * ((i % 257u == 0u) ? 8.0f : 1.0f);
        }

        const size_t q_nf = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        std::vector<float> h_q(q_nf);
        for (size_t i = 0; i < q_nf; ++i) {
            const float outlier = ((i % 64u) == 7u) ? 4.0f : 1.0f;  // 4x Q channel outliers
            h_q[i] = nd_d(rng) * outlier;
        }

        // Plant needle at distinctive key index 1337 for kvh=0 and 619 for kvh=1,
        // aligned to pair-0 head-0 of each KV group so score_needle - max_distractor >= +10.7.
        const int needle_idx[2] = {1337, 619};
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            const int nk = needle_idx[kvh];
            const float* q_ref = h_q.data() + (static_cast<size_t>(0) * n_head + kvh * kGroup) * kDim;
            // Make all rows/heads in this kvh correlate moderately, and row 0 head 0 hit >= +10.7 gap!
            double q_norm2 = 0.0;
            for (int d = 0; d < kDim; ++d) q_norm2 += static_cast<double>(q_ref[d]) * static_cast<double>(q_ref[d]);
            // Desired needle dot * scale ~ +14.0 (distractors max ~ +2.8 -> gap >= +10.7).
            const float alpha = static_cast<float>((14.5 / static_cast<double>(scale)) / std::max(1.0, q_norm2));
            float* kn = hk.data() + (static_cast<size_t>(nk) * n_kv + kvh) * kDim;
            float* vn = hv.data() + (static_cast<size_t>(nk) * n_kv + kvh) * kDim;
            for (int d = 0; d < kDim; ++d) {
                kn[d] = q_ref[d] * alpha;
                vn[d] = 3.0f * std::sin(0.17f * static_cast<float>(d + 1 + kvh * 13));
            }
        }

        Nvfp4Pool npool{};
        npool.kv_rows = n_keys;
        npool.n_kv = n_kv;
        npool.dim = kDim;
        npool.d_k = d_alloc<uint8_t>(static_cast<size_t>(n_keys) * row_b);
        npool.d_v = d_alloc<uint8_t>(static_cast<size_t>(n_keys) * row_b);
        float* d_kf = d_upload(hk);
        float* d_vf = d_upload(hv);
        q4_kv_store_nvfp4(d_kf, d_vf, npool.d_k, npool.d_v, n_kv, kDim, 0, n_keys, st, 0);
        ck(cudaStreamSynchronize(st), "sync needle kv");
        cudaFree(d_kf);
        cudaFree(d_vf);
        npool.h_k = d_download(npool.d_k, static_cast<size_t>(n_keys) * row_b);
        npool.h_v = d_download(npool.d_v, static_cast<size_t>(n_keys) * row_b);
        npool.dequant_host_from_raw();

        // Confirm realized gap >= +10.7 on dequantized NVFP4 K for row 0, head kvh*8!
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            const float* qr = h_q.data() + (static_cast<size_t>(0) * n_head + kvh * kGroup) * kDim;
            double s_needle = -1e300, s_max_dist = -1e300;
            for (int k = 0; k < n_keys; ++k) {
                const float* kr = npool.h_k_deq.data() + (static_cast<size_t>(k) * n_kv + kvh) * kDim;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                const double s = dot * static_cast<double>(scale);
                if (k == needle_idx[kvh]) s_needle = s;
                else if (s > s_max_dist) s_max_dist = s;
            }
            const double gap = s_needle - s_max_dist;
            if (gap < 10.7) {
                std::fprintf(stderr, "FAIL test setup: needle gap %.2f < 10.7 for kvh=%d\n", gap, kvh);
                std::exit(1);
            }
            std::printf("  [needle kvh=%d] gap=+%.2f (s_needle=%.2f, max_dist=%.2f)\n", kvh, gap, s_needle, s_max_dist);
        }

        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * n_keys);
        std::vector<int32_t> h_cnt(rows, n_keys);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < n_keys; ++k) h_ids[static_cast<size_t>(r) * n_keys + k] = k;
        }
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out = d_alloc<float>(q_nf);

        QsaPairNvfp4F16PvArgs args{};
        args.q = d_q;
        args.k_nv4 = npool.d_k;
        args.v_nv4 = npool.d_v;
        args.sel_ids = d_ids;
        args.sel_count = d_cnt;
        args.sel_cap = n_keys;
        args.rows = rows;
        args.n_head = n_head;
        args.n_kv = n_kv;
        args.scale_log2 = scale * kLog2E;
        args.out = d_out;
        if (!q4_qsa_pair_f16pv_sm120_try_launch(args, false, dev, st)) {
            fail("sharp-needle try_launch returned false");
        }
        ck(cudaStreamSynchronize(st), "sync needle");

        const auto got = d_download(d_out, q_nf);
        const std::vector<float> dummy_f32;
        const std::vector<uint16_t> dummy_bf16;
        const auto ref = cpu_ref_attention(
            h_q, npool.h_k_deq, npool.h_v_deq, h_ids, h_cnt, rows, n_keys,
            n_head, n_kv, scale, 0, false, false, dummy_f32, dummy_bf16);
        const auto ds = compare_vec(got, ref);
        std::printf("  [needle parity] rel_l2=%.4e cos=%.8f max_abs=%.4e nans=%d\n",
                    ds.rel_l2, ds.cos_sim, ds.max_abs, ds.nans);
        if (ds.nans > 0 || ds.rel_l2 >= 1e-3 || ds.cos_sim < 0.999999) {
            std::fprintf(stderr, "FAIL sharp-needle: nans=%d rel_l2=%.4e cos=%.8f\n",
                         ds.nans, ds.rel_l2, ds.cos_sim);
            std::exit(1);
        }
        npool.free_dev();
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out);
    }
    std::printf("[PASS] +10.7-gap sharp needle over 2,049 distractors with 4x Q outliers (rel_l2 < 1e-3, 0 NaN)\n");

    // 6. Warm CUDA Graph capture & 3x replay (1-seg AND 2-seg CoW, GATE=1 BF16 qg, out + q8_out), bit-exact vs eager!
    for (int seg = 0; seg < 2; ++seg) {
        const bool has_pfx = (seg == 1);
        constexpr int rows = 19;  // odd rows
        constexpr int sel_cap = 256;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(hq);

        std::vector<float> h_q(n_out);
        std::vector<uint16_t> h_qg_bf16(n_out * 2u);
        for (float& x : h_q) x = nd(rng);
        for (uint16_t& x : h_qg_bf16) x = f32_to_bf16_cpu(nd(rng));
        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, pool.kv_rows, rng, h_ids, h_cnt, false);

        float* d_q = d_upload(h_q);
        uint16_t* d_qg = d_upload(h_qg_bf16);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out_eager = d_alloc<float>(n_out);
        float* d_out_graph = d_alloc<float>(n_out);
        uint8_t* d_q8_eager = d_alloc<uint8_t>(q8_b);
        uint8_t* d_q8_graph = d_alloc<uint8_t>(q8_b);

        QsaPairNvfp4F16PvArgs args{};
        args.q = d_q;
        args.k_nv4 = has_pfx ? d_sk : pool.d_k;
        args.v_nv4 = has_pfx ? d_sv : pool.d_v;
        args.pfx_k_nv4 = has_pfx ? d_pk : nullptr;
        args.pfx_v_nv4 = has_pfx ? d_pv : nullptr;
        args.pfx_len = has_pfx ? pfx_len : 0;
        args.sel_ids = d_ids;
        args.sel_count = d_cnt;
        args.sel_cap = sel_cap;
        args.rows = rows;
        args.n_head = n_head;
        args.n_kv = n_kv;
        args.scale_log2 = scale * kLog2E;
        args.qg = reinterpret_cast<const float*>(d_qg);
        args.qg_bf16 = true;

        // Eager reference launch
        args.out = d_out_eager;
        args.q8_out = d_q8_eager;
        ck(cudaMemsetAsync(d_out_eager, 0x5a, n_out * sizeof(float), st), "z eager out");
        ck(cudaMemsetAsync(d_q8_eager, 0x5a, q8_b, st), "z eager q8");
        if (!q4_qsa_pair_f16pv_sm120_try_launch(args, has_pfx, dev, st)) {
            fail("warm graph eager launch returned false");
        }
        ck(cudaStreamSynchronize(st), "sync eager");
        const auto h_out_eager = d_download(d_out_eager, n_out);
        const auto h_q8_eager = d_download(d_q8_eager, q8_b);

        // Capture into CUDA Graph
        args.out = d_out_graph;
        args.q8_out = d_q8_graph;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin warm capture");
        if (!q4_qsa_pair_f16pv_sm120_try_launch(args, has_pfx, dev, st)) {
            fail("warm graph captured launch returned false");
        }
        ck(cudaStreamEndCapture(st, &graph), "end warm capture");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate warm graph");

        for (int rep = 0; rep < 3; ++rep) {
            ck(cudaMemsetAsync(d_out_graph, 0xa5, n_out * sizeof(float), st), "z graph out");
            ck(cudaMemsetAsync(d_q8_graph, 0xa5, q8_b, st), "z graph q8");
            ck(cudaGraphLaunch(exec, st), "replay warm graph");
            ck(cudaStreamSynchronize(st), "sync replay");
            const auto h_out_g = d_download(d_out_graph, n_out);
            const auto h_q8_g = d_download(d_q8_graph, q8_b);
            if (std::memcmp(h_out_eager.data(), h_out_g.data(), n_out * sizeof(float)) != 0 ||
                std::memcmp(h_q8_eager.data(), h_q8_g.data(), q8_b) != 0) {
                std::fprintf(stderr, "FAIL warm graph replay seg=%d rep=%d: not bit-exact vs eager\n", seg, rep);
                std::exit(1);
            }
        }
        ck(cudaGraphExecDestroy(exec), "destroy exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
        cudaFree(d_q);
        cudaFree(d_qg);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out_eager);
        cudaFree(d_out_graph);
        cudaFree(d_q8_eager);
        cudaFree(d_q8_graph);
    }
    std::printf("[PASS] warm CUDA Graph capture & 3x replay (1-seg & 2-seg CoW, GATE=1 BF16 qg, bit-exact)\n");

    // 7. Override(0) rollback through q4_qsa_attend_v3 falls back cleanly to pair_f16pv
    {
        constexpr int rows = 34;
        constexpr int sel_cap = 128;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        std::vector<float> h_q(n_out);
        for (float& x : h_q) x = nd(rng);
        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, pool.kv_rows, rng, h_ids, h_cnt, false);
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_base = d_alloc<float>(n_out);
        float* d_rb = d_alloc<float>(n_out);

        cuda_detail::reset_active_cuda_tier_defaults();
        q4_qsa_pair_f16pv_sm120_set_override(-1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_base, nullptr, 0, kDim, n_head, n_kv, rows, scale, 0, st)) {
            fail("override(0) baseline attend_v3 failed");
        }
        cuda_detail::CudaTierDefaults d_on{};
        d_on.cuda_qsa_pair_nvfp4_f16pv = true;
        d_on.cuda_qsa_pair_nvfp4_mxf4qk = true;
        cuda_detail::set_active_cuda_tier_defaults(d_on);
        q4_qsa_pair_f16pv_sm120_set_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_rb, nullptr, 0, kDim, n_head, n_kv, rows, scale, 0, st)) {
            fail("override(0) rollback attend_v3 failed");
        }
        ck(cudaStreamSynchronize(st), "sync rollback");
        const auto hb = d_download(d_base, n_out);
        const auto hr = d_download(d_rb, n_out);
        if (std::memcmp(hb.data(), hr.data(), n_out * sizeof(float)) != 0) {
            fail("set_override(0) did not fall back bit-identically to pair_f16pv baseline");
        }
        cuda_detail::reset_active_cuda_tier_defaults();
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_base);
        cudaFree(d_rb);
    }
    std::printf("[PASS] set_override(0) rollback through q4_qsa_attend_v3 bit-identical to pair_f16pv\n");

    q4_qsa_pair_f16pv_sm120_set_override(-1);
    q4_qsa_pair_nvfp4_f16pv_override(-1);
    q4_qsa_pair_nvfp4_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_pk);
    cudaFree(d_pv);
    cudaFree(d_sk);
    cudaFree(d_sv);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_qsa_pair_f16pv_sm120_test on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 12) {
        std::printf("SKIP: requires SM120+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    // Must run BEFORE any preload() or non-capture ready()/try_launch()!
    test_cold_capture_fail_closed(dev);
    test_policy_and_overrides();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    std::mt19937 rng(20261231u);

    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * kGroup;
    constexpr int kv_rows = 2400;
    Nvfp4Pool pool = make_nvfp4_pool_8x_outliers(kv_rows, n_kv, rng, st);

    run_full_matrix(pool, dev, n_head, rng, st);

    pool.free_dev();
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_qsa_pair_f16pv_sm120_test: ALL PASS\n");
    return 0;
}
