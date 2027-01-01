// src/poly/prefill_i8_ws_tma_test.cu - Standalone GPU parity & integration suite for Blackwell sm_120
// warp-specialized 128x128 BK=128 TMA Dense INT8 prefill (prefill_i8_ws_tma_sm120.{hpp,cu}) and DenseTc wiring:
//   1. Layout size helpers, q8_prefill_grp_override (0/32/1/128/256), and baseline/AUTOTUNE=0 rollback policy.
//   2. repack_q8_planes_to_grp (Per-Row=1, G128=128, G256=256) vs CPU ref, zero-padded tails, read-only q8_planes.
//   3. quantize_f32_ws_grp & repack_act_b32_to_grp vs CPU ref (aligned, unaligned/odd ld, zero rows, tail zeroing).
//   4. ws_tma_i8_gemm_segmented across ALL 3 modes (1, 128, 256):
//      - nseg = 1, 2, 3, mixed Store / Add / StoreBF16 (per-segment epi_override)
//      - out_scale != 1.0f, row_gate != nullptr (sigmoid)
//      - non-multiple-of-128 ntok (257, 513, 4096) & n_out (64 paired w/ 1024, 260, 1024, 12288)
//      - k_cols = 384 (G256 -> false, Per-Row & G128 -> true), 512, 2048, 4096
//      - zero weight & activation rows, narrow/small-grid guardrails
//      - exact INT32-accumulated CPU reference parity (FP32 max_abs <= 1e-4, BF16 <= 1 ULP)
//   5. DenseTc end-to-end integration: build_prefill_grp_cache (incl. k_cols=384 G256->G128 fallback, decode
//      q8_planes untouched), Path A (mul_q8_planes_multi), Path B (prepare_q8_act + mul_q8_planes_multi_prepared
//      + mul_q8_prepared w/ row_gate & out_bf16 + narrow hc_down=260 block-32 bypass), release(), rollback.
#include "cuda_hw_topo.hpp"
#include "dense_q8_requant.hpp"
#include "dense_tc.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/quant/dequant.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <random>
#include <vector>

using namespace strata::poly;
namespace q8 = strata::poly::prefill_q8;
namespace req = strata::poly::dense_q8_requant;

namespace {

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

float randn(std::mt19937& rng, float sd = 0.8f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.7f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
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

void make_q8_planes_host(const std::vector<float>& wf, int64_t rows, int64_t cols, std::vector<uint8_t>& planes) {
    const int64_t nb = cols / 32;
    planes.assign(q8::q8_planes_bytes(rows, cols), 0u);
    int8_t* codes = reinterpret_cast<int8_t*>(planes.data());
    uint16_t* scales = reinterpret_cast<uint16_t*>(planes.data() + static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const __half dh = __float2half(amax / 127.0f);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            uint16_t bits = 0;
            std::memcpy(&bits, &dh, 2);
            scales[static_cast<size_t>(r * nb + b)] = bits;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                codes[static_cast<size_t>(r * cols + b * 32 + i)] =
                    static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }
}

uint16_t f32_to_bf16_rn(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t x) -> int32_t {
        if (x & 0x8000u) return -static_cast<int32_t>(x & 0x7FFFu);
        return static_cast<int32_t>(x);
    };
    return std::abs(to_ord(a) - to_ord(b));
}

int f32_ulp_diff(float a, float b) {
    if (a == 0.0f && b == 0.0f) return 0;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    auto to_ord = [](uint32_t x) -> int64_t {
        if (x & 0x80000000u) return -static_cast<int64_t>(x & 0x7FFFFFFFu);
        return static_cast<int64_t>(x);
    };
    const int64_t d = std::llabs(to_ord(ua) - to_ord(ub));
    return d > INT_MAX ? INT_MAX : static_cast<int>(d);
}

// Exact CPU INT32-accumulated reference matching ws_tma_i8_seg_kernel arithmetic.
void cpu_ref_ws_i8_gemm(const int8_t* a_codes, const float* a_scales, int64_t ntok, int64_t k_cols,
                        const int8_t* w_codes, const void* w_scales, int64_t rows, int gsize,
                        float out_scale, const float* row_gate, q8::Epilogue epi,
                        const std::vector<float>& init_dst, int64_t ld_dst,
                        std::vector<float>& ref_f32, std::vector<uint16_t>& ref_bf16) {
    const int64_t a_sc_ld = q8::act_scale_ld(ntok);
    const int64_t w_sc_ld = q8::scale_plane_ld(rows);
    const float* w_sc_f = (gsize == 1) ? static_cast<const float*>(w_scales) : nullptr;
    const uint16_t* w_sc_h = (gsize > 1) ? static_cast<const uint16_t*>(w_scales) : nullptr;
    const int ng = (gsize == 1) ? 1 : static_cast<int>(k_cols / gsize);
    const int g_len = (gsize == 1) ? static_cast<int>(k_cols) : gsize;

    if (epi == q8::Epilogue::StoreBF16) {
        ref_bf16.assign(static_cast<size_t>(ntok * ld_dst), 0u);
    } else {
        ref_f32 = init_dst;
    }

    for (int64_t t = 0; t < ntok; ++t) {
        const float rg_mul = row_gate ? (1.0f / (1.0f + std::exp(-row_gate[t]))) : 1.0f;
        const int8_t* ar = a_codes + t * k_cols;
        for (int64_t r = 0; r < rows; ++r) {
            const int8_t* wr = w_codes + r * k_cols;
            float val = 0.0f;
            if (gsize == 1) {
                int32_t acc = 0;
                for (int64_t k = 0; k < k_cols; ++k) {
                    acc += static_cast<int32_t>(ar[k]) * static_cast<int32_t>(wr[k]);
                }
                val = static_cast<float>(acc) * (a_scales[t] * w_sc_f[r]);
            } else {
                for (int g = 0; g < ng; ++g) {
                    int32_t acc = 0;
                    const int64_t k0 = static_cast<int64_t>(g) * g_len;
                    for (int k = 0; k < g_len; ++k) {
                        acc += static_cast<int32_t>(ar[k0 + k]) * static_cast<int32_t>(wr[k0 + k]);
                    }
                    const float da = a_scales[static_cast<size_t>(g) * a_sc_ld + t];
                    const float dw = __half2float(__ushort_as_half(w_sc_h[static_cast<size_t>(g) * w_sc_ld + r]));
                    val = std::fmaf(static_cast<float>(acc), da * dw, val);
                }
            }
            if (out_scale != 1.0f) val *= out_scale;
            if (row_gate) val *= rg_mul;
            const size_t idx = static_cast<size_t>(t * ld_dst + r);
            if (epi == q8::Epilogue::StoreBF16) {
                ref_bf16[idx] = f32_to_bf16_rn(val);
            } else if (epi == q8::Epilogue::Add) {
                ref_f32[idx] += val;
            } else {
                ref_f32[idx] = val;
            }
        }
    }
}

void test_policy_and_layout() {
    CHECK(q8::act_bytes_ws_grp(0, 128, 1) == 0, "act_bytes_ws_grp zero rows");
    CHECK(q8::act_bytes_ws_grp(257, 192, 1) == 0, "act_bytes_ws_grp non-128 cols");
    CHECK(q8::act_bytes_ws_grp(257, 384, 256) == 0, "act_bytes_ws_grp 384 not mult 256");
    CHECK(q8::act_bytes_ws_grp(257, 384, 128) == ((size_t(257) * 384 + 15) & ~size_t(15)) + 3 * 384 * sizeof(float),
          "act_bytes_ws_grp G128");
    CHECK(q8::act_bytes_ws_grp(257, 512, 1) == ((size_t(257) * 512 + 15) & ~size_t(15)) + 384 * sizeof(float),
          "act_bytes_ws_grp Per-Row");
    CHECK(q8::weight_scales_bytes_ws_grp(64, 512, 1) == 128 * sizeof(float), "weight_scales_bytes_ws_grp Per-Row");
    CHECK(q8::weight_scales_bytes_ws_grp(260, 512, 128) == 4 * 384 * sizeof(uint16_t), "weight_scales_bytes_ws_grp G128");
    CHECK(q8::weight_scales_bytes_ws_grp(260, 512, 256) == 2 * 384 * sizeof(uint16_t), "weight_scales_bytes_ws_grp G256");
    CHECK(q8::weight_scales_bytes_ws_grp(260, 384, 256) == 0, "weight_scales_bytes_ws_grp 384 not mult 256");
    for (int64_t r : {int64_t(64), int64_t(260), int64_t(512), int64_t(2048), int64_t(8192), int64_t(12288)}) {
        for (int64_t c : {int64_t(1024), int64_t(2048), int64_t(4096)}) {
            CHECK(q8::weight_scales_bytes_ws_grp(r, c, 256) == q8::scale_plane_bytes_grp(r, c, 256),
                  "weight_scales_bytes_ws_grp(256) must match scale_plane_bytes_grp(256)");
        }
    }

    // PrefillGrpSpec trailing defaults keep existing 3/4-field brace initializers source-compatible.
    {
        const DenseTc::PrefillGrpSpec sp_default{};
        CHECK(sp_default.ggml_type == -1 && sp_default.gsize == 0 && !sp_default.allow_narrow_seg,
              "PrefillGrpSpec defaults mismatch");
        const DenseTc::PrefillGrpSpec sp_legacy{reinterpret_cast<const void*>(0x1000), 1024, 2048};
        CHECK(sp_legacy.ggml_type == -1 && sp_legacy.gsize == 0 && !sp_legacy.allow_narrow_seg,
              "PrefillGrpSpec 3-field brace init mismatch");
        DenseTc dtc_empty(false);
        const void* w0 = reinterpret_cast<const void*>(0x1000);
        const float sc0 = 1.0f;
        const int no0 = 1024;
        float dummy = 42.0f;
        float* y0 = &dummy;
        CHECK(!dtc_empty.try_mul_transient_ws_tma_multi(&w0, &sc0, &no0, &y0, 1, 2048, &dummy, 512, nullptr),
              "try_mul_transient_ws_tma_multi must return false cleanly on empty transient map");
        CHECK(dummy == 42.0f, "empty transient map rejection must not touch output");
    }

    // Override parsing & backward compatibility (0 -> 32, 1 -> 1, 128 -> 128, 256 -> 256).
    const auto saved_tier = cuda_detail::active_cuda_tier_defaults();
    cuda_detail::set_active_cuda_tier_defaults(cuda_detail::CudaTierDefaults{});
    q8::q8_prefill_grp_override(0);
    CHECK(q8::q8_prefill_grp() == 32 && !q8::q8_prefill_grp_explicit_ws(), "override 0 -> 32");
    q8::q8_prefill_grp_override(32);
    CHECK(q8::q8_prefill_grp() == 32 && !q8::q8_prefill_grp_explicit_ws(), "override 32 -> 32");
    q8::q8_prefill_grp_override(1);
    CHECK(q8::q8_prefill_grp() == 1 && q8::q8_prefill_grp_explicit_ws(), "override 1 -> Per-Row");
    q8::q8_prefill_grp_override(128);
    CHECK(q8::q8_prefill_grp() == 128 && q8::q8_prefill_grp_explicit_ws(), "override 128 -> G128");
    q8::q8_prefill_grp_override(256);
    CHECK(q8::q8_prefill_grp() == 256 && q8::q8_prefill_grp_explicit_ws(), "override 256 -> G256");
    q8::q8_prefill_grp_override(-1);

    // Baseline tier (AUTOTUNE=0) disables ws_tma_i8_enabled().
    q8::q8_tma_bk64_override(-1);
    q8::q8_tc_override(-1);
    CHECK(!q8::ws_tma_i8_enabled(), "baseline tier must keep ws_tma_i8_enabled OFF");

    cuda_detail::set_active_cuda_tier_defaults(saved_tier);
    std::printf("[PASS] policy & layout helpers\n");
}

void test_repack_and_quantizers(std::mt19937& rng, cudaStream_t st) {
    const int64_t n_out = 260;
    const int64_t n_in = 512;
    const int64_t ntok = 257;
    const int64_t sc_ld_w = q8::scale_plane_ld(n_out);
    const int64_t sc_ld_a = q8::act_scale_ld(ntok);

    // Build q8_planes with a zero row (row 13) to test zero-row handling.
    auto hwf = make_randn(static_cast<size_t>(n_out * n_in), rng, 0.9f);
    for (int64_t k = 0; k < n_in; ++k) hwf[static_cast<size_t>(13 * n_in + k)] = 0.0f;
    std::vector<uint8_t> h_planes;
    make_q8_planes_host(hwf, n_out, n_in, h_planes);
    uint8_t* d_planes = d_upload(h_planes);

    for (int gsize : {1, 128, 256}) {
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(n_out * n_in));
        const size_t sc_bytes = q8::weight_scales_bytes_ws_grp(n_out, n_in, gsize);
        uint8_t* d_ws = d_alloc<uint8_t>(sc_bytes);
        // Poison scale buffer to verify zero-padding of tail rows [n_out, sc_ld_w).
        ck(cudaMemsetAsync(d_ws, 0x5A, sc_bytes, st), "poison ws");
        q8::repack_q8_planes_to_grp(d_planes, n_out, n_in, gsize, d_wc, d_ws, st);
        ck(cudaStreamSynchronize(st), "sync repack_w");

        const auto h_wc = d_download(d_wc, static_cast<size_t>(n_out * n_in));
        const auto h_ws = d_download(d_ws, sc_bytes);
        const auto h_planes_after = d_download(d_planes, h_planes.size());
        CHECK(h_planes_after == h_planes, "repack_q8_planes_to_grp mutated source q8_planes");

        // Verify zero-padded tail scales & exact CPU reference on codes/scales.
        const int8_t* src_c = reinterpret_cast<const int8_t*>(h_planes.data());
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(h_planes.data() + static_cast<size_t>(n_out * n_in));
        const int64_t nb32 = n_in / 32;
        if (gsize == 1) {
            const float* got_s = reinterpret_cast<const float*>(h_ws.data());
            for (int64_t r = n_out; r < sc_ld_w; ++r) CHECK(got_s[r] == 0.0f, "Per-Row weight tail scale non-zero");
            CHECK(got_s[13] == 0.0f, "Per-Row zero weight row scale non-zero");
            for (int64_t r = 0; r < n_out; ++r) {
                float amax = 0.0f;
                std::vector<float> vals(static_cast<size_t>(n_in));
                for (int64_t b = 0; b < nb32; ++b) {
                    const float d = __half2float(__ushort_as_half(src_s[r * nb32 + b]));
                    for (int i = 0; i < 32; ++i) {
                        const float v = static_cast<float>(src_c[r * n_in + b * 32 + i]) * d;
                        vals[static_cast<size_t>(b * 32 + i)] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                }
                const float ref_d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                CHECK(std::fabs(got_s[r] - ref_d) <= 1e-6f * std::max(1.0f, ref_d), "Per-Row weight scale mismatch");
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                for (int64_t k = 0; k < n_in; ++k) {
                    int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[k] * id))));
                    CHECK(std::abs(static_cast<int>(h_wc[r * n_in + k]) - q) <= 1, "Per-Row weight code mismatch");
                }
            }
        } else {
            const uint16_t* got_s = reinterpret_cast<const uint16_t*>(h_ws.data());
            const int64_t ng = n_in / gsize;
            for (int64_t g = 0; g < ng; ++g) {
                for (int64_t r = n_out; r < sc_ld_w; ++r) CHECK(got_s[g * sc_ld_w + r] == 0u, "grp weight tail non-zero");
                CHECK(got_s[g * sc_ld_w + 13] == 0u, "grp zero weight row scale non-zero");
            }
            for (int64_t r = 0; r < n_out; ++r) {
                for (int64_t g = 0; g < ng; ++g) {
                    float amax = 0.0f;
                    std::vector<float> vals(static_cast<size_t>(gsize));
                    for (int64_t b = 0; b < gsize / 32; ++b) {
                        const int64_t b32 = g * (gsize / 32) + b;
                        const float d = __half2float(__ushort_as_half(src_s[r * nb32 + b32]));
                        for (int i = 0; i < 32; ++i) {
                            const float v = static_cast<float>(src_c[r * n_in + b32 * 32 + i]) * d;
                            vals[static_cast<size_t>(b * 32 + i)] = v;
                            amax = std::max(amax, std::fabs(v));
                        }
                    }
                    const __half ref_dh = amax > 0.0f ? __float2half(amax / 127.0f) : __float2half(0.0f);
                    const float ref_d = __half2float(ref_dh);
                    const float got_d = __half2float(__ushort_as_half(got_s[g * sc_ld_w + r]));
                    CHECK(std::fabs(got_d - ref_d) <= 1e-6f * std::max(1.0f, ref_d), "grp weight scale mismatch");
                    const float id = ref_d > 0.0f ? (1.0f / ref_d) : 0.0f;
                    for (int k = 0; k < gsize; ++k) {
                        int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[k] * id))));
                        CHECK(std::abs(static_cast<int>(h_wc[r * n_in + g * gsize + k]) - q) <= 1, "grp weight code mismatch");
                    }
                }
            }
        }
        cudaFree(d_wc);
        cudaFree(d_ws);
    }

    // Activation quantizers: aligned, unaligned (odd ld), and repack_act_b32_to_grp.
    const int64_t odd_ld = n_in + 3;
    auto hx = make_randn(static_cast<size_t>(ntok * odd_ld), rng, 1.1f);
    for (int64_t k = 0; k < odd_ld; ++k) hx[static_cast<size_t>(7 * odd_ld + k)] = 0.0f;  // zero token row
    float* d_x = d_upload(hx);
    void* d_b32 = d_alloc<uint8_t>(q8::act_bytes(ntok, n_in));
    q8::quantize_f32(d_x, ntok, n_in, odd_ld, d_b32, st);
    ck(cudaStreamSynchronize(st), "sync quantize_f32");
    const auto h_b32 = d_download(static_cast<uint8_t*>(d_b32), q8::act_bytes(ntok, n_in));

    for (int gsize : {1, 128, 256}) {
        const size_t ab = q8::act_bytes_ws_grp(ntok, n_in, gsize);
        uint8_t* d_act_q = d_alloc<uint8_t>(ab);
        uint8_t* d_act_r = d_alloc<uint8_t>(ab);
        ck(cudaMemsetAsync(d_act_q, 0x5A, ab, st), "poison act_q");
        ck(cudaMemsetAsync(d_act_r, 0x5A, ab, st), "poison act_r");

        q8::quantize_f32_ws_grp(d_x, ntok, n_in, odd_ld, gsize, d_act_q, st);
        q8::repack_act_b32_to_grp(d_b32, ntok, n_in, gsize, d_act_r, st);
        ck(cudaStreamSynchronize(st), "sync act quant/repack");

        const auto h_aq = d_download(d_act_q, ab);
        const auto h_ar = d_download(d_act_r, ab);
        const size_t sc_off = (static_cast<size_t>(ntok * n_in) + 15u) & ~size_t(15u);
        const int64_t ng = (gsize == 1) ? 1 : (n_in / gsize);
        const float* sq = reinterpret_cast<const float*>(h_aq.data() + sc_off);
        const float* sr = reinterpret_cast<const float*>(h_ar.data() + sc_off);
        for (int64_t g = 0; g < ng; ++g) {
            for (int64_t t = ntok; t < sc_ld_a; ++t) {
                CHECK(sq[g * sc_ld_a + t] == 0.0f, "quantize_f32_ws_grp tail non-zero");
                CHECK(sr[g * sc_ld_a + t] == 0.0f, "repack_act_b32_to_grp tail non-zero");
            }
            CHECK(sq[g * sc_ld_a + 7] == 0.0f, "quantize_f32_ws_grp zero row non-zero");
            CHECK(sr[g * sc_ld_a + 7] == 0.0f, "repack_act_b32_to_grp zero row non-zero");
        }

        // Verify repack_act_b32_to_grp exactly matches CPU dequant(b32) -> requant(grp).
        const int8_t* b32_c = reinterpret_cast<const int8_t*>(h_b32.data());
        const float* b32_s = reinterpret_cast<const float*>(h_b32.data() + sc_off);
        const int8_t* got_rc = reinterpret_cast<const int8_t*>(h_ar.data());
        const int64_t g_len = (gsize == 1) ? n_in : gsize;
        for (int64_t t = 0; t < ntok; ++t) {
            for (int64_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                std::vector<float> vals(static_cast<size_t>(g_len));
                for (int64_t k = 0; k < g_len; ++k) {
                    const int64_t col = g * g_len + k;
                    const int64_t b = col >> 5;
                    const float v = static_cast<float>(b32_c[t * n_in + col]) * b32_s[b * sc_ld_a + t];
                    vals[static_cast<size_t>(k)] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                const float ref_d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                CHECK(std::fabs(sr[g * sc_ld_a + t] - ref_d) <= 1e-6f * std::max(1.0f, ref_d),
                      "repack_act_b32_to_grp scale mismatch");
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                for (int64_t k = 0; k < g_len; ++k) {
                    int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[k] * id))));
                    CHECK(std::abs(static_cast<int>(got_rc[t * n_in + g * g_len + k]) - q) <= 1,
                          "repack_act_b32_to_grp code mismatch");
                }
            }
        }
        cudaFree(d_act_q);
        cudaFree(d_act_r);
    }

    cudaFree(d_planes);
    cudaFree(d_x);
    cudaFree(d_b32);
    std::printf("[PASS] repack_q8_planes_to_grp, quantize_f32_ws_grp, repack_act_b32_to_grp\n");
}

void run_gemm_case(std::mt19937& rng, cudaStream_t st, int gsize, int64_t ntok, int64_t k_cols,
                   const std::vector<int64_t>& seg_rows, const std::vector<float>& out_scales,
                   const std::vector<q8::Epilogue>& seg_epis, bool use_row_gate, int64_t ld_pad,
                   bool include_zero_rows, const char* tag, int dst_elem_offset = 0) {
    const int nseg = static_cast<int>(seg_rows.size());
    auto hx = make_randn(static_cast<size_t>(ntok * k_cols), rng, 0.9f);
    if (include_zero_rows && ntok > 9) {
        for (int64_t k = 0; k < k_cols; ++k) hx[static_cast<size_t>(9 * k_cols + k)] = 0.0f;
    }
    float* d_x = d_upload(hx);
    const size_t ab = q8::act_bytes_ws_grp(ntok, k_cols, gsize);
    uint8_t* d_act = d_alloc<uint8_t>(ab);
    q8::quantize_f32_ws_grp(d_x, ntok, k_cols, k_cols, gsize, d_act, st);

    std::vector<float> h_rg;
    float* d_rg = nullptr;
    if (use_row_gate) {
        h_rg = make_randn(static_cast<size_t>(ntok), rng, 1.2f);
        d_rg = d_upload(h_rg);
    }

    struct SegBuf {
        int8_t* d_wc = nullptr;
        uint8_t* d_ws = nullptr;
        float* d_dst_alloc = nullptr;
        float* d_dst = nullptr;
        int64_t ld = 0;
        std::vector<int8_t> h_wc;
        std::vector<uint8_t> h_ws;
        std::vector<float> init_f32;
    };
    std::vector<SegBuf> bufs(static_cast<size_t>(nseg));
    q8::WsTmaSegment segs[q8::kMaxSegments]{};

    for (int s = 0; s < nseg; ++s) {
        const int64_t rows = seg_rows[static_cast<size_t>(s)];
        auto hwf = make_randn(static_cast<size_t>(rows * k_cols), rng, 0.5f);
        if (include_zero_rows && rows > 5) {
            for (int64_t k = 0; k < k_cols; ++k) hwf[static_cast<size_t>(5 * k_cols + k)] = 0.0f;
        }
        std::vector<uint8_t> h_planes;
        make_q8_planes_host(hwf, rows, k_cols, h_planes);
        uint8_t* d_pl = d_upload(h_planes);

        bufs[s].d_wc = d_alloc<int8_t>(static_cast<size_t>(rows * k_cols));
        const size_t wsb = q8::weight_scales_bytes_ws_grp(rows, k_cols, gsize);
        bufs[s].d_ws = d_alloc<uint8_t>(wsb);
        q8::repack_q8_planes_to_grp(d_pl, rows, k_cols, gsize, bufs[s].d_wc, bufs[s].d_ws, st);
        ck(cudaStreamSynchronize(st), "sync seg repack");
        cudaFree(d_pl);

        bufs[s].h_wc = d_download(bufs[s].d_wc, static_cast<size_t>(rows * k_cols));
        bufs[s].h_ws = d_download(bufs[s].d_ws, wsb);
        bufs[s].ld = rows + ld_pad;

        const q8::Epilogue epi = seg_epis[static_cast<size_t>(s)];
        if (epi == q8::Epilogue::StoreBF16) {
            const size_t n16 = static_cast<size_t>(ntok * bufs[s].ld) + static_cast<size_t>(dst_elem_offset);
            std::vector<uint16_t> init16(n16, 0xBEEFu);
            uint16_t* raw16 = d_upload(init16);
            bufs[s].d_dst_alloc = reinterpret_cast<float*>(raw16);
            bufs[s].d_dst = reinterpret_cast<float*>(raw16 + dst_elem_offset);
        } else {
            bufs[s].init_f32 = (epi == q8::Epilogue::Add)
                                   ? make_randn(static_cast<size_t>(ntok * bufs[s].ld), rng, 1.5f)
                                   : std::vector<float>(static_cast<size_t>(ntok * bufs[s].ld), 77.5f);
            std::vector<float> padded(static_cast<size_t>(dst_elem_offset), -99.25f);
            padded.insert(padded.end(), bufs[s].init_f32.begin(), bufs[s].init_f32.end());
            bufs[s].d_dst_alloc = d_upload(padded);
            bufs[s].d_dst = bufs[s].d_dst_alloc + dst_elem_offset;
        }

        segs[s].w = bufs[s].d_wc;
        segs[s].rows = rows;
        segs[s].w_scales = bufs[s].d_ws;
        segs[s].dst = bufs[s].d_dst;
        segs[s].ld_dst = bufs[s].ld;
        segs[s].out_scale = out_scales[static_cast<size_t>(s)];
        segs[s].row_gate = (use_row_gate && (s == 0 || nseg == 1)) ? d_rg : nullptr;
        segs[s].epi_override = static_cast<int>(epi);
    }

    const bool ok = q8::ws_tma_i8_gemm_segmented(segs, nseg, k_cols, d_act, ntok, gsize, q8::Epilogue::Store, st);
    CHECK(ok, tag);
    ck(cudaStreamSynchronize(st), tag);

    const auto h_act = d_download(d_act, ab);
    const size_t sc_off = (static_cast<size_t>(ntok * k_cols) + 15u) & ~size_t(15u);
    const int8_t* a_codes = reinterpret_cast<const int8_t*>(h_act.data());
    const float* a_scales = reinterpret_cast<const float*>(h_act.data() + sc_off);

    for (int s = 0; s < nseg; ++s) {
        const int64_t rows = seg_rows[static_cast<size_t>(s)];
        const q8::Epilogue epi = seg_epis[static_cast<size_t>(s)];
        const float* rg_ptr = (use_row_gate && (s == 0 || nseg == 1)) ? h_rg.data() : nullptr;

        // For large production shapes (e.g. 4096x12288), sample representative tokens covering start/middle/end
        // so CPU reference verification finishes in milliseconds while checking every boundary & tile.
        const bool sample_only = (ntok * rows * k_cols) > (int64_t(1) << 29);
        std::vector<int64_t> check_toks;
        if (!sample_only) {
            check_toks.resize(static_cast<size_t>(ntok));
            for (int64_t t = 0; t < ntok; ++t) check_toks[static_cast<size_t>(t)] = t;
        } else {
            for (int64_t t : {int64_t(0), int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5),
                              int64_t(6), int64_t(7), int64_t(9), int64_t(63), int64_t(64), int64_t(127),
                              int64_t(128), int64_t(255), int64_t(256), ntok / 2, ntok - 129, ntok - 2, ntok - 1}) {
                if (t >= 0 && t < ntok) check_toks.push_back(t);
            }
        }

        if (epi == q8::Epilogue::StoreBF16) {
            const auto got16 = d_download(reinterpret_cast<const uint16_t*>(bufs[s].d_dst),
                                          static_cast<size_t>(ntok * bufs[s].ld));
            if (dst_elem_offset > 0) {
                const auto pre16 = d_download(reinterpret_cast<const uint16_t*>(bufs[s].d_dst_alloc),
                                              static_cast<size_t>(dst_elem_offset));
                for (uint16_t v : pre16) CHECK(v == 0xBEEFu, "BF16 leading guard clobbered");
            }
            int max_ulp = 0;
            const int64_t a_sc_ld = q8::act_scale_ld(ntok);
            const int64_t w_sc_ld = q8::scale_plane_ld(rows);
            const int ng = (gsize == 1) ? 1 : static_cast<int>(k_cols / gsize);
            const int g_len = (gsize == 1) ? static_cast<int>(k_cols) : gsize;
            for (int64_t t : check_toks) {
                const float rg_mul = rg_ptr ? (1.0f / (1.0f + std::exp(-rg_ptr[t]))) : 1.0f;
                for (int64_t r = 0; r < rows; ++r) {
                    float val = 0.0f;
                    if (gsize == 1) {
                        int32_t acc = 0;
                        for (int64_t k = 0; k < k_cols; ++k)
                            acc += static_cast<int32_t>(a_codes[t * k_cols + k]) *
                                   static_cast<int32_t>(bufs[s].h_wc[r * k_cols + k]);
                        val = static_cast<float>(acc) *
                              (a_scales[t] * reinterpret_cast<const float*>(bufs[s].h_ws.data())[r]);
                    } else {
                        const uint16_t* wsh = reinterpret_cast<const uint16_t*>(bufs[s].h_ws.data());
                        for (int g = 0; g < ng; ++g) {
                            int32_t acc = 0;
                            for (int k = 0; k < g_len; ++k)
                                acc += static_cast<int32_t>(a_codes[t * k_cols + g * g_len + k]) *
                                       static_cast<int32_t>(bufs[s].h_wc[r * k_cols + g * g_len + k]);
                            val = std::fmaf(static_cast<float>(acc),
                                            a_scales[g * a_sc_ld + t] * __half2float(__ushort_as_half(wsh[g * w_sc_ld + r])),
                                            val);
                        }
                    }
                    if (out_scales[s] != 1.0f) val *= out_scales[s];
                    if (rg_ptr) val *= rg_mul;
                    const uint16_t ref_u = f32_to_bf16_rn(val);
                    const uint16_t got_u = got16[static_cast<size_t>(t * bufs[s].ld + r)];
                    max_ulp = std::max(max_ulp, bf16_ulp_diff(got_u, ref_u));
                }
                for (int64_t r = rows; r < bufs[s].ld; ++r) {
                    CHECK(got16[static_cast<size_t>(t * bufs[s].ld + r)] == 0xBEEFu, "BF16 padding clobbered");
                }
            }
            const int ulp_limit = rg_ptr ? 1 : 0;
            if (max_ulp > ulp_limit) {
                std::fprintf(stderr, "FAIL %s seg=%d BF16 max_ulp=%d > %d\n", tag, s, max_ulp, ulp_limit);
                std::exit(1);
            }
        } else {
            const auto got = d_download(bufs[s].d_dst, static_cast<size_t>(ntok * bufs[s].ld));
            if (dst_elem_offset > 0) {
                const auto pre = d_download(bufs[s].d_dst_alloc, static_cast<size_t>(dst_elem_offset));
                for (float v : pre) CHECK(v == -99.25f, "FP32 leading guard clobbered");
            }
            double max_abs = 0.0;
            int max_ulp = 0;
            if (!sample_only) {
                std::vector<float> ref_f32;
                std::vector<uint16_t> unused_bf16;
                cpu_ref_ws_i8_gemm(a_codes, a_scales, ntok, k_cols, bufs[s].h_wc.data(), bufs[s].h_ws.data(),
                                   rows, gsize, out_scales[s], rg_ptr, epi, bufs[s].init_f32, bufs[s].ld,
                                   ref_f32, unused_bf16);
                for (int64_t t = 0; t < ntok; ++t) {
                    for (int64_t r = 0; r < rows; ++r) {
                        const size_t idx = static_cast<size_t>(t * bufs[s].ld + r);
                        CHECK(std::isfinite(got[idx]), "non-finite output");
                        if (include_zero_rows && (t == 9 || r == 5) && epi == q8::Epilogue::Store) {
                            CHECK(got[idx] == 0.0f, "zero row must produce exact 0.0");
                        }
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[idx]) - static_cast<double>(ref_f32[idx])));
                        max_ulp = std::max(max_ulp, f32_ulp_diff(got[idx], ref_f32[idx]));
                    }
                    for (int64_t r = rows; r < bufs[s].ld; ++r) {
                        const size_t idx = static_cast<size_t>(t * bufs[s].ld + r);
                        CHECK(got[idx] == bufs[s].init_f32[idx], "FP32 padding clobbered");
                    }
                }
            } else {
                const int64_t a_sc_ld = q8::act_scale_ld(ntok);
                const int64_t w_sc_ld = q8::scale_plane_ld(rows);
                const int ng = (gsize == 1) ? 1 : static_cast<int>(k_cols / gsize);
                const int g_len = (gsize == 1) ? static_cast<int>(k_cols) : gsize;
                for (int64_t t : check_toks) {
                    const float rg_mul = rg_ptr ? (1.0f / (1.0f + std::exp(-rg_ptr[t]))) : 1.0f;
                    for (int64_t r = 0; r < rows; ++r) {
                        float val = 0.0f;
                        if (gsize == 1) {
                            int32_t acc = 0;
                            for (int64_t k = 0; k < k_cols; ++k)
                                acc += static_cast<int32_t>(a_codes[t * k_cols + k]) *
                                       static_cast<int32_t>(bufs[s].h_wc[r * k_cols + k]);
                            val = static_cast<float>(acc) *
                                  (a_scales[t] * reinterpret_cast<const float*>(bufs[s].h_ws.data())[r]);
                        } else {
                            const uint16_t* wsh = reinterpret_cast<const uint16_t*>(bufs[s].h_ws.data());
                            for (int g = 0; g < ng; ++g) {
                                int32_t acc = 0;
                                for (int k = 0; k < g_len; ++k)
                                    acc += static_cast<int32_t>(a_codes[t * k_cols + g * g_len + k]) *
                                           static_cast<int32_t>(bufs[s].h_wc[r * k_cols + g * g_len + k]);
                                val = std::fmaf(static_cast<float>(acc),
                                                a_scales[g * a_sc_ld + t] * __half2float(__ushort_as_half(wsh[g * w_sc_ld + r])),
                                                val);
                            }
                        }
                        if (out_scales[s] != 1.0f) val *= out_scales[s];
                        if (rg_ptr) val *= rg_mul;
                        const size_t idx = static_cast<size_t>(t * bufs[s].ld + r);
                        const float ref_v = (epi == q8::Epilogue::Add) ? (bufs[s].init_f32[idx] + val) : val;
                        CHECK(std::isfinite(got[idx]), "non-finite output");
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[idx]) - static_cast<double>(ref_v)));
                        max_ulp = std::max(max_ulp, f32_ulp_diff(got[idx], ref_v));
                    }
                }
            }
            if (!rg_ptr && max_ulp > 0) {
                std::fprintf(stderr, "FAIL %s seg=%d gsize=%d FP32 max_ulp=%d > 0 (max_abs=%.6g)\n", tag, s, gsize,
                             max_ulp, max_abs);
                std::exit(1);
            }
            if (max_abs > 1e-4) {
                std::fprintf(stderr, "FAIL %s seg=%d gsize=%d max_abs=%.6g > 1e-4\n", tag, s, gsize, max_abs);
                std::exit(1);
            }
        }
    }

    for (auto& b : bufs) {
        cudaFree(b.d_wc);
        cudaFree(b.d_ws);
        cudaFree(b.d_dst_alloc);
    }
    if (d_rg) cudaFree(d_rg);
    cudaFree(d_act);
    cudaFree(d_x);
}

void test_gemm_all_modes(std::mt19937& rng, cudaStream_t st) {
    for (int gsize : {1, 128, 256}) {
        // 1-seg odd ntok=1409 (tok_tiles=12), odd n_out=260 (row_tiles=3 -> 36 >= 32), zero rows, Store, out_scale != 1, row_gate, odd ld_pad=3.
        run_gemm_case(rng, st, gsize, 1409, 512, {260}, {0.75f}, {q8::Epilogue::Store}, true, 3, true,
                      "1seg_1409x260_k512_rg_pad3");
        // Strictly odd rows (261, 65, 129 -> 6 tiles), odd ntok=641 (6 tok_tiles -> 36 >= 32), unaligned ld_pad=+1, unaligned dst base (+1 elem), all 3 epilogues, no row_gate (strict 0-ULP vs CPU).
        run_gemm_case(rng, st, gsize, 641, 512, {261, 65, 129}, {0.85f, 1.0f, 1.15f},
                      {q8::Epilogue::Store, q8::Epilogue::Add, q8::Epilogue::StoreBF16}, false, 1, true,
                      "3seg_odd_641x261+65+129_k512_unalign", 1);
        // Same odd rows (261, 129 -> 5 tiles), odd ntok=769 (7 tok_tiles -> 35 >= 32) + unaligned dst/ld WITH row_gate on Add and StoreBF16.
        run_gemm_case(rng, st, gsize, 769, 512, {261, 129}, {1.0f, 0.7f},
                      {q8::Epilogue::Add, q8::Epilogue::StoreBF16}, true, 3, false,
                      "2seg_odd_769x261+129_k512_rg_unalign", 1);
        // ShExp down exact shape (N=2048, K=512, Add + row_gate) at ntok=513 (odd) and ntok=2048 (aligned).
        run_gemm_case(rng, st, gsize, 513, 512, {2048}, {1.0f}, {q8::Epilogue::Add}, true, 0, true,
                      "1seg_513x2048_k512_add_rg");
        run_gemm_case(rng, st, gsize, 513, 512, {2048}, {0.9f}, {q8::Epilogue::Add}, false, 0, true,
                      "1seg_513x2048_k512_add_norg");
        run_gemm_case(rng, st, gsize, 513, 512, {2048}, {1.0f}, {q8::Epilogue::StoreBF16}, true, 0, false,
                      "1seg_513x2048_k512_bf16_rg");
        // 2-seg Qwen4 gdn_wqkv_gate + beta_alpha pattern (ntok=257 -> tok_tiles=3, n_out=1408+64 -> 12 tiles -> 36 >= 32), StoreBF16 + Add.
        run_gemm_case(rng, st, gsize, 257, 2048, {1408, 64}, {1.0f, 0.5f},
                      {q8::Epilogue::StoreBF16, q8::Epilogue::Add}, false, 0, true, "2seg_257x1408+64_k2048_mixed");
        // 3-seg Qwen4 Q/K/V pattern (n_out=1024, 512, 260), mixed Store / StoreBF16 / Add + row_gate on seg 0.
        run_gemm_case(rng, st, gsize, 513, 2048, {1024, 512, 260}, {1.25f, 1.0f, 0.8f},
                      {q8::Epilogue::Store, q8::Epilogue::StoreBF16, q8::Epilogue::Add}, true, 2, false,
                      "3seg_513x1024+512+260_k2048");
        // Production shape: 4096 x 12288 (K=2048) + 64 (exact Qwen4 GDN wqkv_gate + beta_alpha!).
        run_gemm_case(rng, st, gsize, 4096, 2048, {12288, 64}, {1.0f, 1.0f},
                      {q8::Epilogue::Store, q8::Epilogue::Store}, false, 0, false, "2seg_4096x12288+64_k2048");
        // Wide K=4096 shape (Qwen4 GDN ssm_out) in Store and StoreBF16.
        run_gemm_case(rng, st, gsize, 512, 4096, {2048}, {1.0f}, {q8::Epilogue::Store}, false, 0, false,
                      "1seg_512x2048_k4096");
        run_gemm_case(rng, st, gsize, 512, 4096, {2048}, {1.0f}, {q8::Epilogue::StoreBF16}, false, 0, false,
                      "1seg_512x2048_k4096_bf16");
        // Narrow N=1024 at ntok=4096 (Qwen4 sh_gate_up / qsa_wk_wv) — must NOT be blocked by tiles_128 >= 16!
        run_gemm_case(rng, st, gsize, 4096, 2048, {1024}, {1.0f}, {q8::Epilogue::Store}, false, 0, false,
                      "1seg_4096x1024_k2048");
        std::printf("[PASS] ws_tma_i8_gemm_segmented mode gsize=%d\n", gsize);
    }

    // Small-K cases: K=128 (Per-Row & G128), K=256 (all modes), K=384 (Per-Row & G128; G256 -> false).
    run_gemm_case(rng, st, 1, 513, 128, {1024}, {1.0f}, {q8::Epilogue::Store}, false, 0, false, "k128_per_row");
    run_gemm_case(rng, st, 128, 513, 128, {1024}, {1.0f}, {q8::Epilogue::StoreBF16}, false, 0, false, "k128_g128");
    run_gemm_case(rng, st, 1, 513, 256, {1024}, {1.0f}, {q8::Epilogue::Add}, true, 1, false, "k256_per_row_rg");
    run_gemm_case(rng, st, 1, 513, 384, {1024}, {1.0f}, {q8::Epilogue::Store}, false, 0, false, "k384_per_row");
    run_gemm_case(rng, st, 128, 513, 384, {1024}, {1.0f}, {q8::Epilogue::Store}, false, 0, false, "k384_g128");

    // Guardrail negative checks: G256 w/ k=384, ntok < 256, single narrow segment (total_tiles < 2), small grid < 32.
    {
        int8_t* d_w = d_alloc<int8_t>(1024 * 384);
        float* d_ws = d_alloc<float>(1024);
        float* d_dst = d_alloc<float>(513 * 1024);
        uint8_t* d_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(513, 384, 1));
        q8::WsTmaSegment seg{d_w, 1024, d_ws, d_dst, 1024, 1.0f, nullptr, -1};
        CHECK(!q8::ws_tma_i8_gemm_segmented(&seg, 1, 384, d_act, 513, 256, q8::Epilogue::Store, st),
              "k=384 with gsize=256 must return false");
        CHECK(!q8::ws_tma_i8_gemm_segmented(&seg, 1, 384, d_act, 255, 1, q8::Epilogue::Store, st),
              "ntok=255 < 256 must return false");
        seg.rows = 64;
        CHECK(!q8::ws_tma_i8_gemm_segmented(&seg, 1, 384, d_act, 512, 1, q8::Epilogue::Store, st),
              "single narrow segment total_tiles=1 must return false");
        seg.rows = 256;
        CHECK(!q8::ws_tma_i8_gemm_segmented(&seg, 1, 384, d_act, 256, 1, q8::Epilogue::Store, st),
              "total_tiles*tok_tiles=4 < 32 must return false");
        cudaFree(d_w);
        cudaFree(d_ws);
        cudaFree(d_dst);
        cudaFree(d_act);
    }
    std::printf("[PASS] ws_tma_i8_gemm_segmented k=384 & threshold guardrails\n");
}

void test_dense_tc_integration(std::mt19937& rng, cudaStream_t st) {
    const auto saved_tier = cuda_detail::active_cuda_tier_defaults();
    cuda_detail::CudaTierDefaults sm120_d{};
    sm120_d.q8_tma_bk64 = true;
    sm120_d.q8_ws_tma_bk128 = true;
    sm120_d.q8_prefill_grp = 1;
    cuda_detail::set_active_cuda_tier_defaults(sm120_d);
    q8::q8_tc_override(1);
    q8::q8_tma_bk64_override(1);
    q8::q8_prefill_grp_override(-1);

    CHECK(q8::ws_tma_i8_enabled(), "ws_tma_i8_enabled must be true on sm120 tier");

    const int ntok = 513;
    const int k_cols = 2048;
    const int n_out1 = 1024;
    const int n_out2 = 64;
    const int n_out_hc = 260;  // narrow GR matrix (< 512 -> Path B stays on block-32)
    const int k_384 = 384;

    auto hw1 = make_randn(static_cast<size_t>(n_out1 * k_cols), rng, 0.5f);
    auto hw2 = make_randn(static_cast<size_t>(n_out2 * k_cols), rng, 0.5f);
    auto hwhc = make_randn(static_cast<size_t>(n_out_hc * k_cols), rng, 0.5f);
    auto hw384 = make_randn(static_cast<size_t>(n_out1 * k_384), rng, 0.5f);

    std::vector<uint8_t> hp1, hp2, hphc, hp384;
    make_q8_planes_host(hw1, n_out1, k_cols, hp1);
    make_q8_planes_host(hw2, n_out2, k_cols, hp2);
    make_q8_planes_host(hwhc, n_out_hc, k_cols, hphc);
    make_q8_planes_host(hw384, n_out1, k_384, hp384);

    uint8_t* dp1 = d_upload(hp1);
    uint8_t* dp2 = d_upload(hp2);
    uint8_t* dphc = d_upload(hphc);
    uint8_t* dp384 = d_upload(hp384);

    auto hx = make_randn(static_cast<size_t>(ntok * k_cols), rng, 0.9f);
    auto hx384 = make_randn(static_cast<size_t>(ntok * k_384), rng, 0.9f);
    auto hrg = make_randn(static_cast<size_t>(ntok), rng, 1.0f);
    float* dx = d_upload(hx);
    float* dx384 = d_upload(hx384);
    float* drg = d_upload(hrg);
    float* dy1 = d_alloc<float>(static_cast<size_t>(ntok * n_out1));
    float* dy2 = d_alloc<float>(static_cast<size_t>(ntok * n_out2));
    float* dyhc = d_alloc<float>(static_cast<size_t>(ntok * n_out_hc));
    float* dy384 = d_alloc<float>(static_cast<size_t>(ntok * n_out1));

    size_t free_b = 0, total_b = 0;
    const bool have_grp_cache_headroom =
        (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (size_t(9) << 30));
    if (!have_grp_cache_headroom) {
        std::printf("[SKIP] DenseTc prefill_grp_cache checks (free VRAM %.2f GiB < 9 GiB reserve)\n",
                    static_cast<double>(free_b) / double(1ULL << 30));
    } else {
    for (int gmode : {1, 128, 256}) {
        q8::q8_prefill_grp_override(gmode);
        DenseTc dtc(false);
        const DenseTc::PrefillGrpSpec specs[] = {
            {dp1, n_out1, k_cols},
            {dp2, n_out2, k_cols},
            {dphc, n_out_hc, k_cols},
            {dp384, n_out1, k_384},  // when gmode==256, must cleanly fall back to G128!
            {dp1, 16, k_cols},       // n_out < 32 -> skipped
            {dp1, n_out1, 192},      // n_in % 128 != 0 -> skipped
        };
        dtc.build_prefill_grp_cache(specs, 6, st);
        CHECK(dtc.has_prefill_grp(dp1) && dtc.has_prefill_grp(dp2) && dtc.has_prefill_grp(dphc) &&
                  dtc.has_prefill_grp(dp384),
              "build_prefill_grp_cache must cache valid specs including k=384 fallback");

        // Verify decode q8_planes buffers are 100% untouched.
        CHECK(d_download(dp1, hp1.size()) == hp1, "decode q8_planes dp1 mutated");
        CHECK(d_download(dp2, hp2.size()) == hp2, "decode q8_planes dp2 mutated");

        // Path A: mul_q8_planes_multi (2-seg mixed FP32 + BF16) + k=384 fallback.
        const void* ws_pair[2] = {dp1, dp2};
        const float sc_pair[2] = {0.8f, 1.2f};
        const int no_pair[2] = {n_out1, n_out2};
        float* ys_pair[2] = {dy1, dy2};
        const bool bf16_pair[2] = {false, true};
        CHECK(dtc.mul_q8_planes_multi(ws_pair, sc_pair, no_pair, ys_pair, 2, k_cols, dx, ntok, st, bf16_pair),
              "DenseTc Path A mul_q8_planes_multi failed");
        const void* ws_384[1] = {dp384};
        const float sc_384[1] = {1.0f};
        const int no_384[1] = {n_out1};
        float* ys_384[1] = {dy384};
        CHECK(dtc.mul_q8_planes_multi(ws_384, sc_384, no_384, ys_384, 1, k_384, dx384, ntok, st, nullptr),
              "DenseTc Path A k=384 G256->G128 fallback failed");
        ck(cudaStreamSynchronize(st), "sync Path A");

        // Verify outputs against direct ws_tma_i8_gemm_segmented (bit-exact!).
        const int eff_g384 = (gmode == 256) ? 128 : gmode;
        {
            int8_t* ref_wc = d_alloc<int8_t>(static_cast<size_t>(n_out1 * k_384));
            uint8_t* ref_ws = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out1, k_384, eff_g384));
            uint8_t* ref_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(ntok, k_384, eff_g384));
            float* ref_y = d_alloc<float>(static_cast<size_t>(ntok * n_out1));
            q8::repack_q8_planes_to_grp(dp384, n_out1, k_384, eff_g384, ref_wc, ref_ws, st);
            q8::quantize_f32_ws_grp(dx384, ntok, k_384, k_384, eff_g384, ref_act, st);
            q8::WsTmaSegment seg{ref_wc, n_out1, ref_ws, ref_y, n_out1, 1.0f, nullptr, -1};
            CHECK(q8::ws_tma_i8_gemm_segmented(&seg, 1, k_384, ref_act, ntok, eff_g384, q8::Epilogue::Store, st),
                  "direct ref k384 failed");
            ck(cudaStreamSynchronize(st), "sync direct ref k384");
            const auto got = d_download(dy384, static_cast<size_t>(ntok * n_out1));
            const auto ref = d_download(ref_y, static_cast<size_t>(ntok * n_out1));
            CHECK(got == ref, "DenseTc Path A k=384 must be bit-exact with ws_tma_i8_gemm_segmented");
            cudaFree(ref_wc);
            cudaFree(ref_ws);
            cudaFree(ref_act);
            cudaFree(ref_y);
        }

        // Path B: prepare_q8_act + mul_q8_planes_multi_prepared + mul_q8_prepared (epoch reuse + row_gate + bf16)
        // + narrow hc_down (260 < 512) bypassing WS-TMA cleanly!
        void* act_buf = dtc.prepare_q8_act(ntok, k_cols, n_out1, st);
        CHECK(act_buf != nullptr, "prepare_q8_act failed");
        q8::quantize_f32(dx, ntok, k_cols, k_cols, act_buf, st);
        const uint64_t ep0 = dtc.q8_act_epoch();
        CHECK(dtc.mul_q8_planes_multi_prepared(ws_pair, sc_pair, no_pair, ys_pair, 2, k_cols, ntok, st, nullptr),
              "DenseTc Path B mul_q8_planes_multi_prepared failed");
        CHECK(dtc.q8_act_epoch() == ep0, "mul_q8_planes_multi_prepared must not mutate q8_act_epoch");
        CHECK(dtc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), dp1, 0.9f, k_cols, n_out1, dy1, ntok, st, drg,
                                  true),
              "DenseTc Path B mul_q8_prepared (row_gate + out_bf16) failed");
        CHECK(dtc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), dphc, 1.0f, k_cols, n_out_hc, dyhc, ntok, st),
              "DenseTc Path B narrow hc_down=260 block-32 fallback failed");
        ck(cudaStreamSynchronize(st), "sync Path B");

        // Verify Path B mul_q8_planes_multi_prepared matches repack_act_b32_to_grp + ws_tma_i8_gemm_segmented!
        {
            int8_t* ref_wc = d_alloc<int8_t>(static_cast<size_t>(n_out1 * k_cols));
            uint8_t* ref_ws = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out1, k_cols, gmode));
            uint8_t* ref_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(ntok, k_cols, gmode));
            uint16_t* ref_y16 = d_alloc<uint16_t>(static_cast<size_t>(ntok * n_out1));
            q8::repack_q8_planes_to_grp(dp1, n_out1, k_cols, gmode, ref_wc, ref_ws, st);
            q8::repack_act_b32_to_grp(act_buf, ntok, k_cols, gmode, ref_act, st);
            q8::WsTmaSegment seg{ref_wc, n_out1, ref_ws, reinterpret_cast<float*>(ref_y16), n_out1, 0.9f, drg,
                                 static_cast<int>(q8::Epilogue::StoreBF16)};
            CHECK(q8::ws_tma_i8_gemm_segmented(&seg, 1, k_cols, ref_act, ntok, gmode, q8::Epilogue::StoreBF16, st),
                  "direct Path B ref failed");
            ck(cudaStreamSynchronize(st), "sync direct Path B ref");
            const auto got16 = d_download(reinterpret_cast<const uint16_t*>(dy1), static_cast<size_t>(ntok * n_out1));
            const auto ref16 = d_download(ref_y16, static_cast<size_t>(ntok * n_out1));
            CHECK(got16 == ref16, "DenseTc Path B mul_q8_prepared (row_gate+BF16) must be bit-exact");
            cudaFree(ref_wc);
            cudaFree(ref_ws);
            cudaFree(ref_act);
            cudaFree(ref_y16);
        }

        CHECK(dtc.has_scratch(), "DenseTc should report scratch allocated before release()");
        dtc.release();
        CHECK(!dtc.has_scratch(), "DenseTc::release() must free scratch including q8_act_grp_");
        dtc.clear_prefill_grp_weights();
        CHECK(!dtc.has_prefill_grp(dp1), "clear_prefill_grp_weights must empty cache");
    }

    // Regression: DenseTc(keep_scratch=true) + reserve() MUST report has_scratch() when q8_act_grp_ is allocated
    // and MUST free q8_act_grp_ inside release() so 0 B leaks into Decode!
    {
        q8::q8_prefill_grp_override(1);
        DenseTc dtc_kept(true);
        dtc_kept.note(static_cast<int>(q8::kTypeQ8Planes), k_cols, n_out1);
        dtc_kept.reserve(ntok);
        const DenseTc::PrefillGrpSpec specs[] = {{dp1, n_out1, k_cols}, {dp2, n_out2, k_cols}};
        dtc_kept.build_prefill_grp_cache(specs, 2, st);
        CHECK(dtc_kept.has_prefill_grp(dp1) && dtc_kept.has_prefill_grp(dp2),
              "DenseTc(true) build_prefill_grp_cache failed");
        CHECK(!dtc_kept.has_scratch(), "DenseTc(true) must report !has_scratch() right after reserve()");

        const void* ws_pair[2] = {dp1, dp2};
        const float sc_pair[2] = {1.0f, 1.0f};
        const int no_pair[2] = {n_out1, n_out2};
        float* ys_pair[2] = {dy1, dy2};
        // Tail chunk ineligible for WS-TMA grid (256 toks * 2 tiles = 4 < 32): must skip q8_act_grp_ allocation!
        CHECK(dtc_kept.mul_q8_planes_multi(&ws_pair[1], &sc_pair[1], &no_pair[1], &ys_pair[1], 1, k_cols, dx, 256, st,
                                           nullptr),
              "DenseTc(true) ineligible tail chunk must fall back cleanly");
        CHECK(!dtc_kept.has_scratch(), "ineligible WS-TMA tail chunk must not allocate q8_act_grp_");

        // Path A allocates q8_act_grp_; release() must free it even though kept_ == true.
        CHECK(dtc_kept.mul_q8_planes_multi(ws_pair, sc_pair, no_pair, ys_pair, 2, k_cols, dx, ntok, st, nullptr),
              "DenseTc(true) Path A failed");
        ck(cudaStreamSynchronize(st), "sync kept Path A");
        CHECK(dtc_kept.has_scratch(), "DenseTc(true) must report has_scratch() when q8_act_grp_ is allocated (Path A)");
        dtc_kept.release();
        CHECK(!dtc_kept.has_scratch(), "DenseTc(true)::release() must free q8_act_grp_ after Path A");

        // Path B allocates q8_act_grp_; release() must free it again cleanly.
        void* act_buf = dtc_kept.prepare_q8_act(ntok, k_cols, n_out1, st);
        CHECK(act_buf != nullptr, "DenseTc(true) prepare_q8_act failed");
        q8::quantize_f32(dx, ntok, k_cols, k_cols, act_buf, st);
        CHECK(dtc_kept.mul_q8_planes_multi_prepared(ws_pair, sc_pair, no_pair, ys_pair, 2, k_cols, ntok, st, nullptr),
              "DenseTc(true) Path B failed");
        CHECK(dtc_kept.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), dp1, 1.0f, k_cols, n_out1, dy1, ntok, st),
              "DenseTc(true) Path B single failed");
        ck(cudaStreamSynchronize(st), "sync kept Path B");
        CHECK(dtc_kept.has_scratch(), "DenseTc(true) must report has_scratch() when q8_act_grp_ is allocated (Path B)");
        dtc_kept.release();
        CHECK(!dtc_kept.has_scratch(), "DenseTc(true)::release() must free q8_act_grp_ after Path B");
        dtc_kept.clear_prefill_grp_weights();
    }
    }  // have_grp_cache_headroom

    // Alignment guard regression on quantize_f32_ws_grp & repack_act_b32_to_grp.
    {
        uint8_t* d_unalign = d_alloc<uint8_t>(q8::act_bytes_ws_grp(256, k_cols, 1) + 16u);
        uint8_t* d_b32 = d_alloc<uint8_t>(q8::act_bytes(256, k_cols) + 16u);
        bool caught_q = false;
        try {
            q8::quantize_f32_ws_grp(dx, 256, k_cols, k_cols, 1, d_unalign + 1, st);
        } catch (const std::invalid_argument&) {
            caught_q = true;
        }
        CHECK(caught_q, "quantize_f32_ws_grp must reject unaligned act_out");
        bool caught_r1 = false, caught_r2 = false;
        try {
            q8::repack_act_b32_to_grp(d_b32 + 1, 256, k_cols, 1, d_unalign, st);
        } catch (const std::invalid_argument&) {
            caught_r1 = true;
        }
        try {
            q8::repack_act_b32_to_grp(d_b32, 256, k_cols, 1, d_unalign + 1, st);
        } catch (const std::invalid_argument&) {
            caught_r2 = true;
        }
        CHECK(caught_r1 && caught_r2, "repack_act_b32_to_grp must reject unaligned input/output buffers");
        cudaFree(d_unalign);
        cudaFree(d_b32);
    }

    // Rollback (AUTOTUNE=0 / baseline tier): 0 B allocated, has_prefill_grp == false.
    q8::q8_prefill_grp_override(-1);
    q8::q8_tma_bk64_override(-1);
    cuda_detail::set_active_cuda_tier_defaults(cuda_detail::CudaTierDefaults{});
    {
        DenseTc dtc_off(false);
        const DenseTc::PrefillGrpSpec specs[] = {{dp1, n_out1, k_cols}};
        dtc_off.build_prefill_grp_cache(specs, 1, st);
        CHECK(!dtc_off.has_prefill_grp(dp1), "AUTOTUNE=0 must build 0 prefill grp replicas");
    }

    q8::q8_tc_override(-1);
    cuda_detail::set_active_cuda_tier_defaults(saved_tier);

    cudaFree(dp1);
    cudaFree(dp2);
    cudaFree(dphc);
    cudaFree(dp384);
    cudaFree(dx);
    cudaFree(dx384);
    cudaFree(drg);
    cudaFree(dy1);
    cudaFree(dy2);
    cudaFree(dyhc);
    cudaFree(dy384);
    std::printf("[PASS] DenseTc end-to-end WS-TMA integration & rollback\n");
}

void test_transient_layer_ws_tma(std::mt19937& rng, cudaStream_t st) {
    const auto saved_tier = cuda_detail::active_cuda_tier_defaults();
    // Simulate sm120-8g-wddm-32g: q8_ws_tma_bk128=false, q8_prefill_grp=0, q8_tma_bk64=true,
    // q8_ws_tma_layer_scratch=true -> ws_tma_i8_enabled() is FALSE and prefill_grp_map_ is EMPTY.
    cuda_detail::CudaTierDefaults win8g_d{};
    win8g_d.q8_tma_bk64 = true;
    win8g_d.q8_ws_tma_bk128 = false;
    win8g_d.q8_prefill_grp = 0;
    win8g_d.q8_ws_tma_layer_scratch = true;
    cuda_detail::set_active_cuda_tier_defaults(win8g_d);
    q8::q8_tc_override(1);
    q8::q8_tma_bk64_override(1);
    q8::q8_prefill_grp_override(-1);

    CHECK(!q8::ws_tma_i8_enabled(), "sm120-8g-wddm-32g tier must keep ws_tma_i8_enabled() OFF");

    const int ntok = 513;
    const int k_cols = 2048;
    const int n_out_w1 = 1024;
    const int n_out_ba = 64;    // GDN beta_alpha narrow companion
    const int n_out_sh = 512;   // sh_gate / sh_up shape
    const int k_sh_down = 512;  // sh_down shape (n_in=512 -> must be excluded!)
    const int n_out_hc = 256;   // hc_down shape (n_out=256 -> must be excluded!)

    std::vector<uint8_t> hp1, hp_ba, hp_sh1, hp_sh2, hp_shdown, hp_hc;
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_w1 * k_cols), rng, 0.5f), n_out_w1, k_cols, hp1);
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_ba * k_cols), rng, 0.5f), n_out_ba, k_cols, hp_ba);
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_sh * k_cols), rng, 0.5f), n_out_sh, k_cols, hp_sh1);
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_sh * k_cols), rng, 0.5f), n_out_sh, k_cols, hp_sh2);
    make_q8_planes_host(make_randn(static_cast<size_t>(k_cols * k_sh_down), rng, 0.5f), k_cols, k_sh_down, hp_shdown);
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_hc * k_cols), rng, 0.5f), n_out_hc, k_cols, hp_hc);

    uint8_t* dp1 = d_upload(hp1);
    uint8_t* dp_ba = d_upload(hp_ba);
    uint8_t* dp_sh1 = d_upload(hp_sh1);
    uint8_t* dp_sh2 = d_upload(hp_sh2);
    uint8_t* dp_shdown = d_upload(hp_shdown);
    uint8_t* dp_hc = d_upload(hp_hc);

    auto hx = make_randn(static_cast<size_t>(ntok * k_cols), rng, 0.9f);
    auto hrg = make_randn(static_cast<size_t>(ntok), rng, 1.0f);
    float* dx = d_upload(hx);
    float* drg = d_upload(hrg);
    float* dy1 = d_alloc<float>(static_cast<size_t>(ntok * n_out_w1));
    float* dy_ba = d_alloc<float>(static_cast<size_t>(ntok * n_out_ba));
    float* dy_sh1 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));
    float* dy_sh2 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));

    DenseTc dtc(true);
    dtc.note(static_cast<int>(q8::kTypeQ8Planes), k_cols, n_out_w1);
    dtc.reserve(ntok);
    CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "transient ws_tma scratch must be 0 B before prepare");
    CHECK(!dtc.has_scratch(), "DenseTc(true) must report !has_scratch() right after reserve()");

    // Guardrails: gsize != 1, rollback q8_tma_bk64=0, and >48 MiB ceiling must fail closed (0 B allocated).
    {
        const DenseTc::PrefillGrpSpec one_ok[] = {{dp1, n_out_w1, k_cols}};
        CHECK(!dtc.prepare_transient_layer_ws_tma(one_ok, 1, 128, st), "gsize=128 must be rejected");
        CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "rejected gsize must allocate 0 B");

        q8::q8_tma_bk64_override(0);
        CHECK(!dtc.prepare_transient_layer_ws_tma(one_ok, 1, 1, st), "q8_tma_bk64=0 must reject transient ws_tma");
        CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "q8_tma_bk64=0 must allocate 0 B");
        q8::q8_tma_bk64_override(1);

        q8::q8_prefill_grp_override(32);
        CHECK(!dtc.prepare_transient_layer_ws_tma(one_ok, 1, 1, st), "q8_prefill_grp=32 must reject transient ws_tma");
        CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "q8_prefill_grp=32 must allocate 0 B");
        q8::q8_prefill_grp_override(-1);

        const DenseTc::PrefillGrpSpec over_cap[] = {{dp1, 25000, k_cols}};  // ~50 MiB > 48 MiB cap
        CHECK(!dtc.prepare_transient_layer_ws_tma(over_cap, 1, 1, st), ">48 MiB spec must be rejected");
        CHECK(dtc.q8_layer_ws_tma_bytes() == 0, ">48 MiB rejection must allocate 0 B");
    }

    // Prepare Layer 0: valid wide specs + narrow beta_alpha companion + duplicate + excluded sh_down & hc_down.
    const DenseTc::PrefillGrpSpec layer0_specs[] = {
        {dp1, n_out_w1, k_cols, false},
        {dp1, n_out_w1, k_cols, false},           // duplicate pointer -> deduplicated
        {dp_ba, n_out_ba, k_cols, true},          // narrow GDN companion -> accepted
        {dp_sh1, n_out_sh, k_cols, false},
        {dp_sh2, n_out_sh, k_cols, false},
        {dp_shdown, k_cols, k_sh_down, false},    // n_in == 512 -> EXCLUDED!
        {dp_hc, n_out_hc, k_cols, false},         // n_out == 256 -> EXCLUDED!
    };
    CHECK(dtc.prepare_transient_layer_ws_tma(layer0_specs, 7, 1, st),
          "prepare_transient_layer_ws_tma must succeed for valid layer specs");
    CHECK(!dtc.has_prefill_grp(dp1), "prefill_grp_map_ must stay empty");
    CHECK(dtc.has_transient_ws_tma(dp1) && dtc.has_transient_ws_tma(dp_ba) &&
              dtc.has_transient_ws_tma(dp_sh1) && dtc.has_transient_ws_tma(dp_sh2),
          "valid wide & companion specs must populate transient_grp_map_");
    CHECK(!dtc.has_transient_ws_tma(dp_shdown), "sh_down shape (n_in=512) must be excluded");
    CHECK(!dtc.has_transient_ws_tma(dp_hc), "hc_down shape (n_out=256) must be excluded");
    const size_t alloc0 = dtc.q8_layer_ws_tma_bytes();
    CHECK(alloc0 > 0 && alloc0 <= (size_t(48) << 20), "transient buffer size must be in (0, 48 MiB]");
    CHECK(dtc.has_scratch(), "DenseTc(true) must report has_scratch() while transient buffer is allocated");

    // 1. Direct mul_q8_planes_multi (2-seg GDN pattern {1024, 64}) & 2-seg shared-expert {512, 512}:
    {
        const void* ws_gdn[2] = {dp1, dp_ba};
        const float sc_gdn[2] = {1.0f, 1.0f};
        const int no_gdn[2] = {n_out_w1, n_out_ba};
        float* ys_gdn[2] = {dy1, dy_ba};
        CHECK(dtc.mul_q8_planes_multi(ws_gdn, sc_gdn, no_gdn, ys_gdn, 2, k_cols, dx, ntok, st),
              "transient mul_q8_planes_multi (GDN pair) failed");
        ck(cudaStreamSynchronize(st), "sync transient multi");

        // Compare bit-for-bit against direct ws_tma_i8_gemm_segmented(g=1)!
        int8_t* ref_wc1 = d_alloc<int8_t>(static_cast<size_t>(n_out_w1 * k_cols));
        uint8_t* ref_ws1 = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out_w1, k_cols, 1));
        int8_t* ref_wc2 = d_alloc<int8_t>(static_cast<size_t>(n_out_ba * k_cols));
        uint8_t* ref_ws2 = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out_ba, k_cols, 1));
        uint8_t* ref_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(ntok, k_cols, 1));
        float* ref_y1 = d_alloc<float>(static_cast<size_t>(ntok * n_out_w1));
        float* ref_y2 = d_alloc<float>(static_cast<size_t>(ntok * n_out_ba));
        q8::repack_q8_planes_to_grp(dp1, n_out_w1, k_cols, 1, ref_wc1, ref_ws1, st);
        q8::repack_q8_planes_to_grp(dp_ba, n_out_ba, k_cols, 1, ref_wc2, ref_ws2, st);
        q8::quantize_f32_ws_grp(dx, ntok, k_cols, k_cols, 1, ref_act, st);
        q8::WsTmaSegment segs[2] = {
            {ref_wc1, n_out_w1, ref_ws1, ref_y1, n_out_w1, 1.0f, nullptr, -1},
            {ref_wc2, n_out_ba, ref_ws2, ref_y2, n_out_ba, 1.0f, nullptr, -1},
        };
        CHECK(q8::ws_tma_i8_gemm_segmented(segs, 2, k_cols, ref_act, ntok, 1, q8::Epilogue::Store, st),
              "direct ref transient multi failed");
        ck(cudaStreamSynchronize(st), "sync direct ref transient multi");
        CHECK(d_download(dy1, static_cast<size_t>(ntok * n_out_w1)) ==
                  d_download(ref_y1, static_cast<size_t>(ntok * n_out_w1)),
              "transient mul_q8_planes_multi seg 0 must match direct ws_tma_i8_gemm_segmented(g=1) bit-for-bit");
        CHECK(d_download(dy_ba, static_cast<size_t>(ntok * n_out_ba)) ==
                  d_download(ref_y2, static_cast<size_t>(ntok * n_out_ba)),
              "transient mul_q8_planes_multi seg 1 must match direct ws_tma_i8_gemm_segmented(g=1) bit-for-bit");
        cudaFree(ref_wc1);
        cudaFree(ref_ws1);
        cudaFree(ref_wc2);
        cudaFree(ref_ws2);
        cudaFree(ref_act);
        cudaFree(ref_y1);
        cudaFree(ref_y2);
    }

    // 2. Prepared mul_q8_planes_multi_prepared (2-seg shared-expert {512, 512}) and mul_q8_prepared (single + row_gate + BF16):
    {
        void* act_buf = dtc.prepare_q8_act(ntok, k_cols, n_out_w1, st);
        CHECK(act_buf != nullptr, "prepare_q8_act failed in transient test");
        q8::quantize_f32(dx, ntok, k_cols, k_cols, act_buf, st);

        const void* ws_sh[2] = {dp_sh1, dp_sh2};
        const float sc_sh[2] = {1.0f, 1.0f};
        const int no_sh[2] = {n_out_sh, n_out_sh};
        float* ys_sh[2] = {dy_sh1, dy_sh2};
        CHECK(dtc.mul_q8_planes_multi_prepared(ws_sh, sc_sh, no_sh, ys_sh, 2, k_cols, ntok, st),
              "transient mul_q8_planes_multi_prepared failed");
        CHECK(dtc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), dp1, 0.85f, k_cols, n_out_w1, dy1, ntok, st,
                                  drg, true),
              "transient mul_q8_prepared (single + row_gate + out_bf16) failed");
        ck(cudaStreamSynchronize(st), "sync transient prepared");

        // Compare bit-for-bit against direct repack_act_b32_to_grp + ws_tma_i8_gemm_segmented(g=1)!
        int8_t* ref_wc1 = d_alloc<int8_t>(static_cast<size_t>(n_out_w1 * k_cols));
        uint8_t* ref_ws1 = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out_w1, k_cols, 1));
        int8_t* ref_wc_s1 = d_alloc<int8_t>(static_cast<size_t>(n_out_sh * k_cols));
        uint8_t* ref_ws_s1 = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out_sh, k_cols, 1));
        int8_t* ref_wc_s2 = d_alloc<int8_t>(static_cast<size_t>(n_out_sh * k_cols));
        uint8_t* ref_ws_s2 = d_alloc<uint8_t>(q8::weight_scales_bytes_ws_grp(n_out_sh, k_cols, 1));
        uint8_t* ref_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(ntok, k_cols, 1));
        float* ref_y_s1 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));
        float* ref_y_s2 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));
        uint16_t* ref_y16 = d_alloc<uint16_t>(static_cast<size_t>(ntok * n_out_w1));
        q8::repack_q8_planes_to_grp(dp1, n_out_w1, k_cols, 1, ref_wc1, ref_ws1, st);
        q8::repack_q8_planes_to_grp(dp_sh1, n_out_sh, k_cols, 1, ref_wc_s1, ref_ws_s1, st);
        q8::repack_q8_planes_to_grp(dp_sh2, n_out_sh, k_cols, 1, ref_wc_s2, ref_ws_s2, st);
        q8::repack_act_b32_to_grp(act_buf, ntok, k_cols, 1, ref_act, st);
        q8::WsTmaSegment segs_sh[2] = {
            {ref_wc_s1, n_out_sh, ref_ws_s1, ref_y_s1, n_out_sh, 1.0f, nullptr, -1},
            {ref_wc_s2, n_out_sh, ref_ws_s2, ref_y_s2, n_out_sh, 1.0f, nullptr, -1},
        };
        CHECK(q8::ws_tma_i8_gemm_segmented(segs_sh, 2, k_cols, ref_act, ntok, 1, q8::Epilogue::Store, st),
              "direct ref transient sh failed");
        q8::WsTmaSegment seg_single{ref_wc1, n_out_w1, ref_ws1, reinterpret_cast<float*>(ref_y16), n_out_w1, 0.85f,
                                    drg, static_cast<int>(q8::Epilogue::StoreBF16)};
        CHECK(q8::ws_tma_i8_gemm_segmented(&seg_single, 1, k_cols, ref_act, ntok, 1, q8::Epilogue::StoreBF16, st),
              "direct ref transient single failed");
        ck(cudaStreamSynchronize(st), "sync direct ref transient prepared");
        CHECK(d_download(dy_sh1, static_cast<size_t>(ntok * n_out_sh)) ==
                  d_download(ref_y_s1, static_cast<size_t>(ntok * n_out_sh)),
              "transient mul_q8_planes_multi_prepared seg 0 must match direct ws_tma bit-for-bit");
        CHECK(d_download(dy_sh2, static_cast<size_t>(ntok * n_out_sh)) ==
                  d_download(ref_y_s2, static_cast<size_t>(ntok * n_out_sh)),
              "transient mul_q8_planes_multi_prepared seg 1 must match direct ws_tma bit-for-bit");
        CHECK(d_download(reinterpret_cast<const uint16_t*>(dy1), static_cast<size_t>(ntok * n_out_w1)) ==
                  d_download(ref_y16, static_cast<size_t>(ntok * n_out_w1)),
              "transient mul_q8_prepared (single) must match direct ws_tma bit-for-bit");
        cudaFree(ref_wc1);
        cudaFree(ref_ws1);
        cudaFree(ref_wc_s1);
        cudaFree(ref_ws_s1);
        cudaFree(ref_wc_s2);
        cudaFree(ref_ws_s2);
        cudaFree(ref_act);
        cudaFree(ref_y_s1);
        cudaFree(ref_y_s2);
        cudaFree(ref_y16);
    }

    // 3. Reuse single buffer across layers without reallocation:
    {
        const DenseTc::PrefillGrpSpec layer1_specs[] = {{dp_sh1, n_out_sh, k_cols, false}};
        CHECK(dtc.prepare_transient_layer_ws_tma(layer1_specs, 1, 1, st), "layer 1 reuse prepare failed");
        CHECK(dtc.q8_layer_ws_tma_bytes() == alloc0, "smaller layer must reuse existing buffer without reallocation");
        CHECK(!dtc.has_transient_ws_tma(dp1) && dtc.has_transient_ws_tma(dp_sh1),
              "layer 1 prepare must replace layer 0 map entries");
    }

    // 3b. Direct q8_prefill_grp_override(32) disables active_ws_tma_grp_map() immediately even with populated map:
    {
        q8::q8_prefill_grp_override(32);
        CHECK(dtc.has_transient_ws_tma(dp_sh1), "transient map stays populated until cleared");
        const void* ws1[1] = {dp_sh1};
        const float sc1[1] = {1.0f};
        const int no1[1] = {n_out_sh};
        float* ys1[1] = {dy_sh1};
        CHECK(dtc.mul_q8_planes_multi(ws1, sc1, no1, ys1, 1, k_cols, dx, ntok, st),
              "q8_prefill_grp=32 rollback fallback to block-32 failed");
        ck(cudaStreamSynchronize(st), "sync q8_prefill_grp=32 rollback");

        uint8_t* ref_act32 = d_alloc<uint8_t>(q8::act_bytes(ntok, k_cols));
        uint16_t* ref_sct = d_alloc<uint16_t>(q8::scale_plane_bytes(n_out_sh, k_cols) / sizeof(uint16_t));
        float* ref_y32 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));
        q8::quantize_f32(dx, ntok, k_cols, k_cols, ref_act32, st);
        q8::transpose_scales(q8::q8_planes_scales(dp_sh1, n_out_sh, k_cols), n_out_sh, k_cols, ref_sct, st);
        CHECK(q8::gemm(reinterpret_cast<const int8_t*>(dp_sh1), ref_sct, n_out_sh, k_cols, ref_act32, ntok, ref_y32,
                       n_out_sh, q8::Epilogue::Store, st, 1.0f),
              "direct block-32 ref for grp=32 rollback failed");
        ck(cudaStreamSynchronize(st), "sync direct block-32 ref for grp=32 rollback");
        CHECK(d_download(dy_sh1, static_cast<size_t>(ntok * n_out_sh)) ==
                  d_download(ref_y32, static_cast<size_t>(ntok * n_out_sh)),
              "q8_prefill_grp_override(32) must immediately roll back active_ws_tma_grp_map() to block-32 bit-for-bit");
        cudaFree(ref_act32);
        cudaFree(ref_sct);
        cudaFree(ref_y32);
        q8::q8_prefill_grp_override(-1);
    }

    // 4. clear_transient_layer_ws_tma(false) clears map (cleanly falling back to block-32) while keeping buffer:
    {
        dtc.clear_transient_layer_ws_tma(false);
        CHECK(!dtc.has_transient_ws_tma(dp_sh1), "clear_transient_layer_ws_tma(false) must empty transient_grp_map_");
        CHECK(dtc.q8_layer_ws_tma_bytes() == alloc0, "clear(false) must keep reusable GPU buffer allocated");

        const void* ws1[1] = {dp_sh1};
        const float sc1[1] = {1.0f};
        const int no1[1] = {n_out_sh};
        float* ys1[1] = {dy_sh1};
        CHECK(dtc.mul_q8_planes_multi(ws1, sc1, no1, ys1, 1, k_cols, dx, ntok, st),
              "post-clear(false) fallback to block-32 failed");
        ck(cudaStreamSynchronize(st), "sync block-32 fallback");

        // Verify fallback matches direct block-32 prefill_q8::gemm bit-for-bit!
        uint8_t* ref_act32 = d_alloc<uint8_t>(q8::act_bytes(ntok, k_cols));
        uint16_t* ref_sct = d_alloc<uint16_t>(q8::scale_plane_bytes(n_out_sh, k_cols) / sizeof(uint16_t));
        float* ref_y32 = d_alloc<float>(static_cast<size_t>(ntok * n_out_sh));
        q8::quantize_f32(dx, ntok, k_cols, k_cols, ref_act32, st);
        q8::transpose_scales(q8::q8_planes_scales(dp_sh1, n_out_sh, k_cols), n_out_sh, k_cols, ref_sct, st);
        CHECK(q8::gemm(reinterpret_cast<const int8_t*>(dp_sh1), ref_sct, n_out_sh, k_cols, ref_act32, ntok, ref_y32,
                       n_out_sh, q8::Epilogue::Store, st, 1.0f),
              "direct block-32 ref failed");
        ck(cudaStreamSynchronize(st), "sync direct block-32 ref");
        CHECK(d_download(dy_sh1, static_cast<size_t>(ntok * n_out_sh)) ==
                  d_download(ref_y32, static_cast<size_t>(ntok * n_out_sh)),
              "post-clear(false) must fall back to block-32 bit-for-bit");
        cudaFree(ref_act32);
        cudaFree(ref_sct);
        cudaFree(ref_y32);
    }

    // 5. release() frees BOTH q8_layer_ws_tma_buf_ AND q8_act_grp_ (0 B permanent Decode VRAM even with kept_==true):
    dtc.release();
    CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "DenseTc::release() must free q8_layer_ws_tma_buf_");
    CHECK(!dtc.has_scratch(), "DenseTc(true)::release() must report !has_scratch() after freeing transient + q8_act_grp_");

    q8::q8_tc_override(-1);
    q8::q8_tma_bk64_override(-1);
    q8::q8_prefill_grp_override(-1);
    cuda_detail::set_active_cuda_tier_defaults(saved_tier);

    cudaFree(dp1);
    cudaFree(dp_ba);
    cudaFree(dp_sh1);
    cudaFree(dp_sh2);
    cudaFree(dp_shdown);
    cudaFree(dp_hc);
    cudaFree(dx);
    cudaFree(drg);
    cudaFree(dy1);
    cudaFree(dy_ba);
    cudaFree(dy_sh1);
    cudaFree(dy_sh2);
    std::printf("[PASS] DenseTc per-layer transient WS-TMA scratch (g=1) parity, filters, reuse, & release\n");
}

std::vector<uint8_t> make_synth_kquant_blocks(int ggml_type, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t rb = req::row_bytes(ggml_type, cols);
    CHECK(rb > 0, "make_synth_kquant_blocks: invalid type or cols");
    const int64_t nsb = cols >> 8;
    const size_t sb_bytes = rb / static_cast<size_t>(nsb);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0u);
    auto rand_byte = [&]() -> uint8_t { return static_cast<uint8_t>(rng() & 0xffu); };
    auto put_u16 = [](uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xffu);
        p[1] = static_cast<uint8_t>(v >> 8);
    };
    auto f2h = [](float v) -> uint16_t {
        const __half h = __float2half(v);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, 2);
        return bits;
    };
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t sb = 0; sb < nsb; ++sb) {
            uint8_t* b = out.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * sb_bytes;
            if (((r * 131 + sb * 17) & 63) == 7) continue;  // exercise zero-scale superblocks
            if (ggml_type == 13) {  // Q5_K: 176 B
                const float d = 0.001f + 0.002f * static_cast<float>(u01(rng));
                const float dmin = d * (14.5f + 2.0f * static_cast<float>(u01(rng)));
                put_u16(b + 0, f2h(d));
                put_u16(b + 2, f2h(dmin));
                for (size_t i = 4; i < 176; ++i) b[i] = rand_byte();
            } else if (ggml_type == 14) {  // Q6_K: 210 B (2-byte aligned)
                for (size_t i = 0; i < 192; ++i) b[i] = rand_byte();
                for (size_t i = 0; i < 16; ++i) {
                    const int sc = static_cast<int>(rng() % 129u) - 64;
                    b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                }
                const float d = 0.0005f + 0.0015f * static_cast<float>(u01(rng));
                put_u16(b + 208, f2h(d));
            } else {
                CHECK(false, "make_synth_kquant_blocks: expected Q5_K(13) or Q6_K(14)");
            }
        }
    }
    return out;
}

void check_kquant_fp32_accuracy(int ggml_type, const std::vector<uint8_t>& h_blocks, int64_t n_out, int64_t n_in,
                                const std::vector<float>& hx, int64_t ntok, const std::vector<float>& got,
                                float out_scale, const char* tag) {
    const size_t rb = (ggml_type == 8) ? (static_cast<size_t>(n_in / 32) * sizeof(BlockQ8_0))
                                       : req::row_bytes(ggml_type, n_in);
    CHECK(rb > 0, "check_kquant_fp32_accuracy: invalid type or n_in");
    std::vector<float> w_row(static_cast<size_t>(n_in));
    // Sample rows covering start/middle/end so CPU FP32 check stays fast while validating every tile.
    std::vector<int64_t> sample_t = {0, 1, 7, 127, 128, ntok / 2, ntok - 1};
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, err2 = 0.0;
    for (int64_t r = 0; r < n_out; r += 7) {
        CHECK(strata::quant::dequant_row(static_cast<strata::quant::Type>(ggml_type),
                                         h_blocks.data() + static_cast<size_t>(r) * rb, w_row.data(), n_in),
              "dequant_row failed");
        for (int64_t t : sample_t) {
            if (t < 0 || t >= ntok) continue;
            double ref = 0.0;
            const float* xr = &hx[static_cast<size_t>(t * n_in)];
            for (int64_t k = 0; k < n_in; ++k) ref += static_cast<double>(xr[k]) * static_cast<double>(w_row[k]);
            ref *= static_cast<double>(out_scale);
            const double g = static_cast<double>(got[static_cast<size_t>(t * n_out + r)]);
            CHECK(std::isfinite(g), tag);
            dot += ref * g;
            n_ref += ref * ref;
            n_got += g * g;
            const double d = g - ref;
            err2 += d * d;
        }
    }
    const double cos_sim = (n_ref > 0.0 && n_got > 0.0) ? (dot / std::sqrt(n_ref * n_got)) : 0.0;
    const double rel_l2 = (n_ref > 0.0) ? std::sqrt(err2 / n_ref) : 0.0;
    if (cos_sim < 0.999 || rel_l2 > 0.04) {
        std::fprintf(stderr, "FAIL %s: cos_sim=%.6f rel_l2=%.6f\n", tag, cos_sim, rel_l2);
        std::exit(1);
    }
}

void test_transient_kquant_layer_ws_tma(std::mt19937& rng, cudaStream_t st) {
    const auto saved_tier = cuda_detail::active_cuda_tier_defaults();
    cuda_detail::CudaTierDefaults win8g_d{};
    win8g_d.q8_tma_bk64 = true;
    win8g_d.q8_ws_tma_bk128 = false;
    win8g_d.q8_prefill_grp = 0;
    win8g_d.q8_ws_tma_layer_scratch = true;
    win8g_d.dense_q8_requant = true;
    cuda_detail::set_active_cuda_tier_defaults(win8g_d);
    q8::q8_tc_override(1);
    q8::q8_tma_bk64_override(1);
    q8::q8_prefill_grp_override(-1);
    DenseTc::q8_requant_override(1);

    const int ntok = 513;
    const int k_cols = 2048;
    const int n_out_q5 = 1024;    // GDN wqkv_gate (Q5_K)
    const int n_out_ba = 64;      // GDN beta_alpha (kTypeQ8Planes companion)
    const int n_out_q6a = 1024;   // QSA wq (Q6_K, 2-byte aligned offset +2)
    const int n_out_q6b = 512;    // QSA wk (Q6_K)
    const int n_out_q6c = 512;    // QSA wv (Q6_K)
    const int n_out_sh = 512;     // ShExp q8_planes (g=1)

    const auto h_q5 = make_synth_kquant_blocks(13 /*Q5_K*/, n_out_q5, k_cols, rng);
    const auto h_q6a = make_synth_kquant_blocks(14 /*Q6_K*/, n_out_q6a, k_cols, rng);
    const auto h_q6b = make_synth_kquant_blocks(14 /*Q6_K*/, n_out_q6b, k_cols, rng);
    const auto h_q6c = make_synth_kquant_blocks(14 /*Q6_K*/, n_out_q6c, k_cols, rng);
    std::vector<uint8_t> h_ba, h_sh;
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_ba * k_cols), rng, 0.5f), n_out_ba, k_cols, h_ba);
    make_q8_planes_host(make_randn(static_cast<size_t>(n_out_sh * k_cols), rng, 0.5f), n_out_sh, k_cols, h_sh);

    uint8_t* d_q5 = d_upload(h_q5);
    // Offset Q6_K pointer by +2 bytes to prove 2-byte alignment is accepted (NOT rejected on 16-byte check!).
    std::vector<uint8_t> h_q6a_pad(h_q6a.size() + 2u, 0u);
    std::memcpy(h_q6a_pad.data() + 2u, h_q6a.data(), h_q6a.size());
    uint8_t* d_q6a_alloc = d_upload(h_q6a_pad);
    const uint8_t* d_q6a = d_q6a_alloc + 2u;
    uint8_t* d_q6b = d_upload(h_q6b);
    uint8_t* d_q6c = d_upload(h_q6c);
    uint8_t* d_ba = d_upload(h_ba);
    uint8_t* d_sh = d_upload(h_sh);

    const auto hx = make_randn(static_cast<size_t>(ntok * k_cols), rng, 0.9f);
    float* dx = d_upload(hx);
    float* dy_q5 = d_alloc<float>(static_cast<size_t>(ntok * n_out_q5));
    float* dy_ba = d_alloc<float>(static_cast<size_t>(ntok * n_out_ba));
    float* dy_q6a = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6a));
    float* dy_q6b = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6b));
    float* dy_q6c = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6c));

    DenseTc dtc(true);
    dtc.note(static_cast<int>(q8::kTypeQ8Planes), k_cols, n_out_sh);
    dtc.reserve(ntok);

    // 1. Mixed K-quant (g=256) + q8_planes companion (g=256) + independent q8_planes (g=1) in one layer slab.
    const DenseTc::PrefillGrpSpec specs[] = {
        {d_q5, n_out_q5, k_cols, /*allow_narrow_seg=*/false, 13 /*Q5_K*/, 256},
        {d_ba, n_out_ba, k_cols, /*allow_narrow_seg=*/true, static_cast<int>(q8::kTypeQ8Planes), 256},
        {d_q6a, n_out_q6a, k_cols, /*allow_narrow_seg=*/false, 14 /*Q6_K*/, 256},
        {d_q6b, n_out_q6b, k_cols, /*allow_narrow_seg=*/true, 14 /*Q6_K*/, 256},
        {d_q6c, n_out_q6c, k_cols, /*allow_narrow_seg=*/true, 14 /*Q6_K*/, 256},
        {d_sh, n_out_sh, k_cols, /*allow_narrow_seg=*/false, static_cast<int>(q8::kTypeQ8Planes), 1},
    };
    CHECK(dtc.prepare_transient_layer_ws_tma(specs, 6, 1, st),
          "prepare_transient_layer_ws_tma must accept mixed K-quant (g=256) + q8_planes (g=256 & g=1)");
    CHECK(dtc.has_transient_ws_tma(d_q5) && dtc.has_transient_ws_tma(d_ba) &&
              dtc.has_transient_ws_tma(d_q6a) && dtc.has_transient_ws_tma(d_q6b) &&
              dtc.has_transient_ws_tma(d_q6c) && dtc.has_transient_ws_tma(d_sh),
          "all 6 K-quant (incl. 2B-aligned Q6_K) & q8_planes specs must populate transient_grp_map_");
    CHECK(dtc.q8_layer_ws_tma_bytes() > 0 && dtc.q8_layer_ws_tma_bytes() <= (size_t(48) << 20),
          "K-quant transient slab must stay within 48 MiB ceiling");

    // 2. Mixed 2-segment {Q5_K, kTypeQ8Planes} with seg_bf16 = {true, false} (direct FP32 x AND prepared b32 act).
    {
        const void* ws_gdn[2] = {d_q5, d_ba};
        const float sc_gdn[2] = {1.0f, 1.0f};
        const int no_gdn[2] = {n_out_q5, n_out_ba};
        float* ys_gdn[2] = {dy_q5, dy_ba};
        const bool seg_bf16[2] = {true, false};
        CHECK(dtc.try_mul_transient_ws_tma_multi(ws_gdn, sc_gdn, no_gdn, ys_gdn, 2, k_cols, dx, ntok, st, seg_bf16),
              "transient 2-seg {Q5_K, q8_planes} seg_bf16={true,false} direct failed");
        ck(cudaStreamSynchronize(st), "sync transient 2-seg direct");

        // Compare bit-for-bit against direct dequant_to_q8_planes_grp(Q5_K, 256) + repack(ba, 256) + ws_tma_i8!
        int8_t* ref_c1 = d_alloc<int8_t>(static_cast<size_t>(n_out_q5 * k_cols));
        uint16_t* ref_s1 = d_alloc<uint16_t>(q8::weight_scales_bytes_ws_grp(n_out_q5, k_cols, 256) / sizeof(uint16_t));
        int8_t* ref_c2 = d_alloc<int8_t>(static_cast<size_t>(n_out_ba * k_cols));
        uint16_t* ref_s2 = d_alloc<uint16_t>(q8::weight_scales_bytes_ws_grp(n_out_ba, k_cols, 256) / sizeof(uint16_t));
        uint8_t* ref_act = d_alloc<uint8_t>(q8::act_bytes_ws_grp(ntok, k_cols, 256));
        uint16_t* ref_y1_bf16 = d_alloc<uint16_t>(static_cast<size_t>(ntok * n_out_q5));
        float* ref_y2 = d_alloc<float>(static_cast<size_t>(ntok * n_out_ba));

        req::dequant_to_q8_planes_grp(13, d_q5, 0, n_out_q5, k_cols, 256, ref_c1, ref_s1, st);
        q8::repack_q8_planes_to_grp(d_ba, n_out_ba, k_cols, 256, ref_c2, ref_s2, st);
        q8::quantize_f32_ws_grp(dx, ntok, k_cols, k_cols, 256, ref_act, st);
        q8::WsTmaSegment rsegs[2] = {
            {ref_c1, n_out_q5, ref_s1, reinterpret_cast<float*>(ref_y1_bf16), n_out_q5, 1.0f, nullptr,
             static_cast<int>(q8::Epilogue::StoreBF16)},
            {ref_c2, n_out_ba, ref_s2, ref_y2, n_out_ba, 1.0f, nullptr, -1},
        };
        CHECK(q8::ws_tma_i8_gemm_segmented(rsegs, 2, k_cols, ref_act, ntok, 256, q8::Epilogue::Store, st),
              "direct ref 2-seg {Q5_K, q8_planes} failed");
        ck(cudaStreamSynchronize(st), "sync direct ref 2-seg");
        const auto got_bf16 = d_download(reinterpret_cast<const uint16_t*>(dy_q5), static_cast<size_t>(ntok * n_out_q5));
        const auto ref_bf16 = d_download(ref_y1_bf16, static_cast<size_t>(ntok * n_out_q5));
        CHECK(got_bf16 == ref_bf16, "2-seg {Q5_K, q8_planes} seg0 BF16 must match direct ws_tma(g=256) bit-for-bit");
        CHECK(d_download(dy_ba, static_cast<size_t>(ntok * n_out_ba)) ==
                  d_download(ref_y2, static_cast<size_t>(ntok * n_out_ba)),
              "2-seg {Q5_K, q8_planes} seg1 FP32 must match direct ws_tma(g=256) bit-for-bit");

        // Also check Q5_K FP32 reference accuracy by converting BF16 output back to FP32.
        std::vector<float> got_q5_f32(got_bf16.size());
        for (size_t i = 0; i < got_bf16.size(); ++i) {
            uint32_t u = static_cast<uint32_t>(got_bf16[i]) << 16;
            std::memcpy(&got_q5_f32[i], &u, sizeof(float));
        }
        check_kquant_fp32_accuracy(13, h_q5, n_out_q5, k_cols, hx, ntok, got_q5_f32, 1.0f, "Q5_K transient BF16");

        // Prepared b32 activation path: must reuse epoch without mutating q8_act_epoch().
        void* act_b32 = dtc.prepare_q8_act(ntok, k_cols, 0, st);
        CHECK(act_b32 != nullptr, "prepare_q8_act failed in K-quant test");
        q8::quantize_f32(dx, ntok, k_cols, k_cols, act_b32, st);
        const uint64_t ep0 = dtc.q8_act_epoch();
        CHECK(dtc.try_mul_transient_ws_tma_multi(ws_gdn, sc_gdn, no_gdn, ys_gdn, 2, k_cols, nullptr, ntok, st,
                                                 seg_bf16, /*prepared_b32_act=*/true),
              "transient 2-seg {Q5_K, q8_planes} prepared_b32_act=true failed");
        CHECK(dtc.q8_act_epoch() == ep0, "prepared_b32_act=true must not mutate q8_act_epoch");
        q8::repack_act_b32_to_grp(act_b32, ntok, k_cols, 256, ref_act, st);
        CHECK(q8::ws_tma_i8_gemm_segmented(rsegs, 2, k_cols, ref_act, ntok, 256, q8::Epilogue::Store, st),
              "direct ref 2-seg prepared failed");
        ck(cudaStreamSynchronize(st), "sync transient 2-seg prepared");
        CHECK(d_download(reinterpret_cast<const uint16_t*>(dy_q5), static_cast<size_t>(ntok * n_out_q5)) ==
                  d_download(ref_y1_bf16, static_cast<size_t>(ntok * n_out_q5)),
              "2-seg prepared seg0 BF16 must match repack_act_b32_to_grp + ws_tma(g=256) bit-for-bit");
        CHECK(d_download(dy_ba, static_cast<size_t>(ntok * n_out_ba)) ==
                  d_download(ref_y2, static_cast<size_t>(ntok * n_out_ba)),
              "2-seg prepared seg1 FP32 must match repack_act_b32_to_grp + ws_tma(g=256) bit-for-bit");

        cudaFree(ref_c1);
        cudaFree(ref_s1);
        cudaFree(ref_c2);
        cudaFree(ref_s2);
        cudaFree(ref_act);
        cudaFree(ref_y1_bf16);
        cudaFree(ref_y2);
    }

    // 3. 3-segment {Q6_K, Q6_K, Q6_K} (QSA wq+wk+wv shape, incl. 2B-aligned d_q6a) + FP32 reference accuracy.
    {
        const void* ws_qkv[3] = {d_q6a, d_q6b, d_q6c};
        const float sc_qkv[3] = {1.0f, 0.9f, 1.1f};
        const int no_qkv[3] = {n_out_q6a, n_out_q6b, n_out_q6c};
        float* ys_qkv[3] = {dy_q6a, dy_q6b, dy_q6c};
        CHECK(dtc.try_mul_transient_ws_tma_multi(ws_qkv, sc_qkv, no_qkv, ys_qkv, 3, k_cols, dx, ntok, st),
              "transient 3-seg {Q6_K, Q6_K, Q6_K} direct failed");
        ck(cudaStreamSynchronize(st), "sync transient 3-seg");
        const auto got_a = d_download(dy_q6a, static_cast<size_t>(ntok * n_out_q6a));
        const auto got_b = d_download(dy_q6b, static_cast<size_t>(ntok * n_out_q6b));
        const auto got_c = d_download(dy_q6c, static_cast<size_t>(ntok * n_out_q6c));
        check_kquant_fp32_accuracy(14, h_q6a, n_out_q6a, k_cols, hx, ntok, got_a, 1.0f, "Q6_K 3-seg wq");
        check_kquant_fp32_accuracy(14, h_q6b, n_out_q6b, k_cols, hx, ntok, got_b, 0.9f, "Q6_K 3-seg wk");
        check_kquant_fp32_accuracy(14, h_q6c, n_out_q6c, k_cols, hx, ntok, got_c, 1.1f, "Q6_K 3-seg wv");

        // Also test DenseTc::mul, DenseTc::mul_q8_requant_prepared_act(g=32), and DenseTc::mul_pair routing!
        float* dy_single = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6a));
        CHECK(dtc.mul(nullptr, 14 /*Q6_K*/, d_q6a, k_cols, n_out_q6a, dx, dy_single, ntok, st),
              "DenseTc::mul(Q6_K) transient ws_tma routing failed");
        CHECK(dtc.q8_req_bytes() == 0, "DenseTc::mul(Q6_K) transient hit must not allocate q8_req scratch");
        ck(cudaStreamSynchronize(st), "sync DenseTc::mul(Q6_K)");
        CHECK(d_download(dy_single, static_cast<size_t>(ntok * n_out_q6a)) == got_a,
              "DenseTc::mul(Q6_K) must match 3-seg seg0 (scale=1.0) bit-for-bit");

        void* req_act = dtc.prepare_q8_requant_act(ntok, k_cols, 32, st);
        CHECK(req_act != nullptr, "prepare_q8_requant_act(g=32) failed");
        q8::quantize_f32(dx, ntok, k_cols, k_cols, req_act, st);
        CHECK(dtc.mul_q8_requant_prepared_act(14 /*Q6_K*/, d_q6a, 1.0f, k_cols, n_out_q6a, dy_single, ntok, 32, st),
              "DenseTc::mul_q8_requant_prepared_act(Q6_K, g=32) transient ws_tma routing failed");
        CHECK(dtc.q8_req_bytes() == 0,
              "DenseTc::mul_q8_requant_prepared_act(Q6_K, g=32) transient hit must not allocate q8_req scratch");
        ck(cudaStreamSynchronize(st), "sync mul_q8_requant_prepared_act(Q6_K)");
        check_kquant_fp32_accuracy(14, h_q6a, n_out_q6a, k_cols, hx, ntok,
                                   d_download(dy_single, static_cast<size_t>(ntok * n_out_q6a)), 1.0f,
                                   "Q6_K mul_q8_requant_prepared_act");

        float* dy_p1 = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6b));
        float* dy_p2 = d_alloc<float>(static_cast<size_t>(ntok * n_out_q6c));
        CHECK(dtc.mul_pair(nullptr, 14, d_q6b, 0.9f, n_out_q6b, 14, d_q6c, 1.1f, n_out_q6c,
                           k_cols, dx, dy_p1, dy_p2, ntok, st),
              "DenseTc::mul_pair(Q6_K, Q6_K) transient ws_tma routing failed");
        CHECK(dtc.q8_req_bytes() == 0, "DenseTc::mul_pair(Q6_K, Q6_K) transient hit must not allocate q8_req scratch");
        ck(cudaStreamSynchronize(st), "sync mul_pair(Q6_K, Q6_K)");
        CHECK(d_download(dy_p1, static_cast<size_t>(ntok * n_out_q6b)) == got_b,
              "DenseTc::mul_pair seg0 must match 3-seg seg1 bit-for-bit");
        CHECK(d_download(dy_p2, static_cast<size_t>(ntok * n_out_q6c)) == got_c,
              "DenseTc::mul_pair seg1 must match 3-seg seg2 bit-for-bit");

        // Case B mixed pair: {Q5_K (transient in transient_grp_map_), raw Q8_0 (type 8, NOT in transient_grp_map_)}
        // (exact UD-IQ2_XS GDN {wqkv_gate=Q5_K, beta_alpha=Q8_0} fallback shape!) in both argument orders.
        {
            const int n_out_q80 = 64;
            const auto h_q80_f32 = make_randn(static_cast<size_t>(n_out_q80 * k_cols), rng, 0.5f);
            const int64_t nb = k_cols / 32;
            std::vector<uint8_t> h_q80_raw(static_cast<size_t>(n_out_q80 * nb) * sizeof(BlockQ8_0), 0u);
            BlockQ8_0* blks = reinterpret_cast<BlockQ8_0*>(h_q80_raw.data());
            for (int64_t r = 0; r < n_out_q80; ++r) {
                for (int64_t b = 0; b < nb; ++b) {
                    const float* p = &h_q80_f32[static_cast<size_t>(r * k_cols + b * 32)];
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
                    const __half dh = __float2half(amax / 127.0f);
                    const float df = __half2float(dh);
                    const float id = df > 0.0f ? (1.0f / df) : 0.0f;
                    uint16_t dbits = 0;
                    std::memcpy(&dbits, &dh, 2);
                    BlockQ8_0 blk{};
                    blk.d = dbits;
                    for (int i = 0; i < 32; ++i) {
                        const int q = static_cast<int>(std::lrintf(p[i] * id));
                        blk.qs[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                    }
                    blks[static_cast<size_t>(r * nb + b)] = blk;
                }
            }
            uint8_t* d_q80 = d_upload(h_q80_raw);
            float* dy_q80 = d_alloc<float>(static_cast<size_t>(ntok * n_out_q80));
            CHECK(dtc.has_transient_ws_tma(d_q5) && !dtc.has_transient_ws_tma(d_q80),
                  "Case B setup: Q5_K must be transient and raw Q8_0 must not be in transient map");

            CHECK(dtc.mul_pair(nullptr, 13 /*Q5_K*/, d_q5, 1.0f, n_out_q5,
                               8 /*Q8_0*/, d_q80, 0.85f, n_out_q80, k_cols, dx, dy_q5, dy_q80, ntok, st),
                  "DenseTc::mul_pair Case B (transient Q5_K + raw Q8_0) failed");
            CHECK(dtc.q8_req_bytes() == 0,
                  "DenseTc::mul_pair Case B (transient Q5_K + raw Q8_0) must not allocate q8_req scratch");
            ck(cudaStreamSynchronize(st), "sync mul_pair Case B forward");
            check_kquant_fp32_accuracy(13, h_q5, n_out_q5, k_cols, hx, ntok,
                                       d_download(dy_q5, static_cast<size_t>(ntok * n_out_q5)), 1.0f,
                                       "Case B mul_pair Q5_K (seg0)");
            check_kquant_fp32_accuracy(8, h_q80_raw, n_out_q80, k_cols, hx, ntok,
                                       d_download(dy_q80, static_cast<size_t>(ntok * n_out_q80)), 0.85f,
                                       "Case B mul_pair Q8_0 (seg1)");

            // Symmetric order: (raw Q8_0, transient Q5_K) exercising req2_tr!
            CHECK(dtc.mul_pair(nullptr, 8 /*Q8_0*/, d_q80, 0.85f, n_out_q80,
                               13 /*Q5_K*/, d_q5, 1.0f, n_out_q5, k_cols, dx, dy_q80, dy_q5, ntok, st),
                  "DenseTc::mul_pair Case B (raw Q8_0 + transient Q5_K) failed");
            CHECK(dtc.q8_req_bytes() == 0,
                  "DenseTc::mul_pair Case B (raw Q8_0 + transient Q5_K) must not allocate q8_req scratch");
            ck(cudaStreamSynchronize(st), "sync mul_pair Case B symmetric");
            check_kquant_fp32_accuracy(8, h_q80_raw, n_out_q80, k_cols, hx, ntok,
                                       d_download(dy_q80, static_cast<size_t>(ntok * n_out_q80)), 0.85f,
                                       "Case B symmetric Q8_0 (seg0)");
            check_kquant_fp32_accuracy(13, h_q5, n_out_q5, k_cols, hx, ntok,
                                       d_download(dy_q5, static_cast<size_t>(ntok * n_out_q5)), 1.0f,
                                       "Case B symmetric Q5_K (seg1)");

            cudaFree(d_q80);
            cudaFree(dy_q80);
        }

        cudaFree(dy_single);
        cudaFree(dy_p1);
        cudaFree(dy_p2);
    }

    // 4. Tail chunk fallback (n=128 < 256) & safety invariants: must return false without corrupting outputs!
    {
        const std::vector<float> poison(static_cast<size_t>(ntok * n_out_q5), -123.5f);
        ck(cudaMemcpy(dy_q5, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice), "poison dy_q5");
        const void* ws1[1] = {d_q5};
        const float sc1[1] = {1.0f};
        const int no1[1] = {n_out_q5};
        float* ys1[1] = {dy_q5};
        CHECK(!dtc.try_mul_transient_ws_tma_multi(ws1, sc1, no1, ys1, 1, k_cols, dx, /*n=*/128, st),
              "tail chunk n=128 < 256 must return false");

        // g0 mismatch ({Q5_K g=256, q8_planes g=1}) must return false without corrupting outputs.
        const void* ws_mis[2] = {d_q5, d_sh};
        const float sc_mis[2] = {1.0f, 1.0f};
        const int no_mis[2] = {n_out_q5, n_out_sh};
        float* ys_mis[2] = {dy_q5, dy_q6b};
        CHECK(!dtc.try_mul_transient_ws_tma_multi(ws_mis, sc_mis, no_mis, ys_mis, 2, k_cols, dx, ntok, st),
              "g0 mismatch (256 vs 1) must return false");

        // Missing segment must return false without falling through to q8_planes transpose/gemm.
        const void* ws_miss[2] = {d_q5, dx};
        CHECK(!dtc.try_mul_transient_ws_tma_multi(ws_miss, sc_mis, no_mis, ys_mis, 2, k_cols, dx, ntok, st),
              "missing segment must return false");

        // Explicit q8_prefill_grp=32 rollback must return false cleanly.
        q8::q8_prefill_grp_override(32);
        CHECK(!dtc.try_mul_transient_ws_tma_multi(ws1, sc1, no1, ys1, 1, k_cols, dx, ntok, st),
              "q8_prefill_grp_override(32) must disable try_mul_transient_ws_tma_multi");
        q8::q8_prefill_grp_override(-1);

        ck(cudaStreamSynchronize(st), "sync poison check");
        CHECK(d_download(dy_q5, poison.size()) == poison,
              "rejected try_mul_transient_ws_tma_multi calls must never corrupt output buffer");

        // prepared_b32_act=true with q8_act_ == nullptr (fresh un-prepared DenseTc) must return false.
        DenseTc dtc_no_act(false);
        const DenseTc::PrefillGrpSpec sp_one[] = {{d_q5, n_out_q5, k_cols, false, 13, 256}};
        CHECK(dtc_no_act.prepare_transient_layer_ws_tma(sp_one, 1, 256, st), "dtc_no_act prepare failed");
        CHECK(!dtc_no_act.try_mul_transient_ws_tma_multi(ws1, sc1, no1, ys1, 1, k_cols, nullptr, ntok, st, nullptr,
                                                         /*prepared_b32_act=*/true),
              "prepared_b32_act=true with q8_act_==nullptr must return false");
        dtc_no_act.clear_transient_layer_ws_tma(/*free_buf=*/true);
        CHECK(dtc_no_act.q8_layer_ws_tma_bytes() == 0, "clear_transient_layer_ws_tma(true) must free buffer");
    }

    // 5. STRATA_POLY_DENSE_Q8_REQUANT=0 rollback disables K-quant transient prep while keeping q8_planes intact.
    {
        DenseTc::q8_requant_override(0);
        const DenseTc::PrefillGrpSpec rb_specs[] = {
            {d_q5, n_out_q5, k_cols, false, 13, 256},
            {d_q6a, n_out_q6a, k_cols, false, 14, 256},
            {d_sh, n_out_sh, k_cols, false, static_cast<int>(q8::kTypeQ8Planes), 1},
        };
        CHECK(dtc.prepare_transient_layer_ws_tma(rb_specs, 3, 1, st),
              "DENSE_Q8_REQUANT=0 must still prepare q8_planes specs");
        CHECK(!dtc.has_transient_ws_tma(d_q5) && !dtc.has_transient_ws_tma(d_q6a),
              "DENSE_Q8_REQUANT=0 must skip K-quant transient prep");
        CHECK(dtc.has_transient_ws_tma(d_sh), "DENSE_Q8_REQUANT=0 must keep q8_planes intact");
        DenseTc::q8_requant_override(1);
    }

    // 6. clear_transient_layer_ws_tma(true) & release() free transient slab cleanly (0 B permanent VRAM).
    dtc.clear_transient_layer_ws_tma(/*free_buf=*/true);
    CHECK(dtc.q8_layer_ws_tma_bytes() == 0, "clear_transient_layer_ws_tma(true) must free q8_layer_ws_tma_buf_");
    CHECK(!dtc.has_transient_ws_tma(d_sh), "clear_transient_layer_ws_tma(true) must clear map");
    dtc.release();
    CHECK(!dtc.has_scratch(), "DenseTc::release() must leave 0 B transient/grouped scratch");

    DenseTc::q8_requant_override(-1);
    q8::q8_tc_override(-1);
    q8::q8_tma_bk64_override(-1);
    q8::q8_prefill_grp_override(-1);
    cuda_detail::set_active_cuda_tier_defaults(saved_tier);

    cudaFree(d_q5);
    cudaFree(d_q6a_alloc);
    cudaFree(d_q6b);
    cudaFree(d_q6c);
    cudaFree(d_ba);
    cudaFree(d_sh);
    cudaFree(dx);
    cudaFree(dy_q5);
    cudaFree(dy_ba);
    cudaFree(dy_q6a);
    cudaFree(dy_q6b);
    cudaFree(dy_q6c);
    std::printf("[PASS] DenseTc per-layer transient K-quant WS-TMA (g=256) parity, mixed segs, fallback & rollback\n");
}

struct BenchSpec {
    const char* name;
    int gsize;
    int64_t ntok;
    int64_t k_cols;
    std::vector<int64_t> seg_rows;
    std::vector<q8::Epilogue> seg_epis;
    bool use_row_gate;
};

void bench_one_shape(const BenchSpec& sp, cudaStream_t st) {
    const int nseg = static_cast<int>(sp.seg_rows.size());
    const size_t ab = q8::act_bytes_ws_grp(sp.ntok, sp.k_cols, sp.gsize);
    uint8_t* d_act = d_alloc<uint8_t>(ab);
    ck(cudaMemsetAsync(d_act, 0x01, ab, st), "bench act memset");

    float* d_rg = nullptr;
    if (sp.use_row_gate) {
        d_rg = d_alloc<float>(static_cast<size_t>(sp.ntok));
        ck(cudaMemsetAsync(d_rg, 0, static_cast<size_t>(sp.ntok) * sizeof(float), st), "bench rg memset");
    }

    q8::WsTmaSegment segs[q8::kMaxSegments]{};
    std::vector<void*> to_free;
    int64_t total_n = 0;
    for (int s = 0; s < nseg; ++s) {
        const int64_t rows = sp.seg_rows[static_cast<size_t>(s)];
        total_n += rows;
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(rows * sp.k_cols));
        const size_t wsb = q8::weight_scales_bytes_ws_grp(rows, sp.k_cols, sp.gsize);
        uint8_t* d_ws = d_alloc<uint8_t>(wsb);
        const q8::Epilogue epi = sp.seg_epis[static_cast<size_t>(s)];
        const size_t dst_bytes = static_cast<size_t>(sp.ntok * rows) *
                                 (epi == q8::Epilogue::StoreBF16 ? sizeof(uint16_t) : sizeof(float));
        void* d_dst = d_alloc<uint8_t>(dst_bytes);
        ck(cudaMemsetAsync(d_wc, 0x02, static_cast<size_t>(rows * sp.k_cols), st), "bench wc");
        ck(cudaMemsetAsync(d_ws, 0x3C, wsb, st), "bench ws");
        ck(cudaMemsetAsync(d_dst, 0, dst_bytes, st), "bench dst");
        to_free.push_back(d_wc);
        to_free.push_back(d_ws);
        to_free.push_back(d_dst);
        segs[s] = {d_wc, rows, d_ws, static_cast<float*>(d_dst), rows, 1.0f,
                   (sp.use_row_gate && s == 0) ? d_rg : nullptr, static_cast<int>(epi)};
    }

    constexpr int kWarm = 10;
    constexpr int kIters = 50;
    for (int i = 0; i < kWarm; ++i) {
        CHECK(q8::ws_tma_i8_gemm_segmented(segs, nseg, sp.k_cols, d_act, sp.ntok, sp.gsize, q8::Epilogue::Store, st),
              sp.name);
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "eventCreate0");
    ck(cudaEventCreate(&e1), "eventCreate1");
    ck(cudaEventRecord(e0, st), "record0");
    for (int i = 0; i < kIters; ++i) {
        q8::ws_tma_i8_gemm_segmented(segs, nseg, sp.k_cols, d_act, sp.ntok, sp.gsize, q8::Epilogue::Store, st);
    }
    ck(cudaEventRecord(e1, st), "record1");
    ck(cudaEventSynchronize(e1), "eventSync");
    float total_ms = 0.0f;
    ck(cudaEventElapsedTime(&total_ms, e0, e1), "elapsed");
    const double avg_ms = static_cast<double>(total_ms) / kIters;
    const double ops = 2.0 * static_cast<double>(sp.ntok) * static_cast<double>(total_n) * static_cast<double>(sp.k_cols);
    const double tops = (ops / (avg_ms * 1e-3)) * 1e-12;
    std::printf("BENCH %-30s g=%-3d M=%-4lld N=%-6lld K=%-4lld | %7.4f ms | %7.2f TOPS\n",
                sp.name, sp.gsize, static_cast<long long>(sp.ntok), static_cast<long long>(total_n),
                static_cast<long long>(sp.k_cols), avg_ms, tops);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (void* p : to_free) cudaFree(p);
    if (d_rg) cudaFree(d_rg);
    cudaFree(d_act);
}

void run_bench_suite(cudaStream_t st) {
    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "getDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "getDeviceProps");
    std::printf("Device: %s (SM %d.%d, %d SMs, smemOptin=%zu B)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.sharedMemPerBlockOptin);

    std::vector<BenchSpec> specs;
    for (int64_t m : {int64_t(2048), int64_t(4096)}) {
        specs.push_back({"GDN wqkv_gate+ba (Store)", 1, m, 2048, {12288, 64}, {q8::Epilogue::Store, q8::Epilogue::Store}, false});
        specs.push_back({"GDN wqkv_gate+ba (BF16)",  1, m, 2048, {12288, 64}, {q8::Epilogue::StoreBF16, q8::Epilogue::Store}, false});
        specs.push_back({"GDN wo (BF16)",            1, m, 4096, {2048},      {q8::Epilogue::StoreBF16}, false});
        specs.push_back({"QSA qkv (BF16)",           1, m, 2048, {8192, 512, 512}, {q8::Epilogue::StoreBF16, q8::Epilogue::StoreBF16, q8::Epilogue::StoreBF16}, false});
        specs.push_back({"QSA wo (BF16)",            1, m, 4096, {2048},      {q8::Epilogue::StoreBF16}, false});
        specs.push_back({"ShExp gu (Store)",         1, m, 2048, {512, 512},  {q8::Epilogue::Store, q8::Epilogue::Store}, false});
        specs.push_back({"ShExp down (Add+rg)",      1, m, 512,  {2048},      {q8::Epilogue::Add}, true});
    }
    // Also spot-check G128 and G256 epilogue improvements on representative shapes.
    for (int g : {128, 256}) {
        specs.push_back({"GDN wqkv_gate+ba (BF16)", g, 4096, 2048, {12288, 64}, {q8::Epilogue::StoreBF16, q8::Epilogue::Store}, false});
        specs.push_back({"QSA qkv (BF16)",          g, 4096, 2048, {8192, 512, 512}, {q8::Epilogue::StoreBF16, q8::Epilogue::StoreBF16, q8::Epilogue::StoreBF16}, false});
        specs.push_back({"ShExp down (Add+rg)",     g, 4096, 512,  {2048},      {q8::Epilogue::Add}, true});
    }
    for (const auto& sp : specs) bench_one_shape(sp, st);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench_only = true;
        }
    }

    if (!bench_only) test_policy_and_layout();

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    if (!q8::ws_tma_i8_device_supported()) {
        std::printf("SKIP: active GPU does not support SM90+ WS-TMA INT8\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");

    if (bench_only) {
        run_bench_suite(st);
        ck(cudaStreamDestroy(st), "cudaStreamDestroy");
        return 0;
    }

    std::mt19937 rng(20261230u);

    test_repack_and_quantizers(rng, st);
    test_gemm_all_modes(rng, st);
    test_dense_tc_integration(rng, st);
    test_transient_layer_ws_tma(rng, st);
    test_transient_kquant_layer_ws_tma(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASS: poly_prefill_i8_ws_tma_test\n");
    return 0;
}
