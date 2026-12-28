// src/poly/prefill_q8_fuse_test.cu - Standalone CUDA SM80+ parity suite for
// opt-in CUDA prefill zero-roundtrip q8_planes fusions (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P=1):
//   - Policy env parser & runtime override (default OFF)
//   - q4_swiglu_clamp_q8_planes vs swiglu_clamp + prefill_q8::quantize_f32 (0-ULP; finite/inf clamp, odd rows, unaligned, tail zeroing)
//   - q4_gdn_prompt_fused_q8p vs q4_gdn_prompt_fused + prefill_q8::quantize_f32 (0-ULP; HV=32/48, sigmoid/SiLU, odd/even rows)
//   - prompt_attn_pair_{q8,nvfp4} direct q8p_act + quantize_f32_slice tail fallback + zero_act_scale_tail vs unfused (0-ULP)
//   - prefill_q8::gemm & gemm_q8_0 row_gate sigmoid epilogue (0-ULP; Tile64 & Tile128/BK64 TMA, out_scale=1 & !=1)
//   - DenseTc static pre-transposed q8_planes weight scales vs dynamic transpose_scales (0-ULP)
//   - q4_gr_up_mean_tc_q8p (WRITE_MIXED=true/false) + DenseTc::q8_act_epoch + mul_q8_planes_multi_prepared (0-ULP)
//   - DenseTc::mul_bf16_with_shgate vs separate DenseTc::mul(BF16) + FP64 sh_gate_inp dot ref (router 0-ULP, shgate ~1e-6)
#include "dense_tc.hpp"
#include "prefill_q8_fuse_policy.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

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

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

float randn(std::mt19937& rng, float sd = 1.0f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.9f) {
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

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

void make_q8_0(const std::vector<float>& wf, int64_t rows, int64_t cols, std::vector<BlockQ8_0>& out) {
    const int64_t nb = cols / 32;
    out.resize(static_cast<size_t>(rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const __half dh = __float2half(amax / 127.0f);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            BlockQ8_0 blk{};
            std::memcpy(&blk.d, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                blk.qs[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
            out[static_cast<size_t>(r * nb + b)] = blk;
        }
    }
}

void verify_q8_act_bit_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
                             int64_t rows, int64_t cols, const char* tag) {
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t sc_off = (code_bytes + 15u) & ~size_t(15u);
    const int64_t nb = cols >> 5;
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const size_t sc_floats = static_cast<size_t>(nb) * static_cast<size_t>(sc_ld);
    if (got.size() < sc_off + sc_floats * sizeof(float) || ref.size() < sc_off + sc_floats * sizeof(float)) {
        fail("verify_q8_act_bit_exact: short buffer");
    }
    if (std::memcmp(got.data(), ref.data(), code_bytes) != 0) {
        for (size_t i = 0; i < code_bytes; ++i) {
            if (got[i] != ref[i]) {
                std::fprintf(stderr, "FAIL %s: code mismatch at byte %zu (row=%zu col=%zu): got=%d ref=%d\n",
                             tag, i, i / static_cast<size_t>(cols), i % static_cast<size_t>(cols),
                             static_cast<int>(static_cast<int8_t>(got[i])),
                             static_cast<int>(static_cast<int8_t>(ref[i])));
                std::exit(1);
            }
        }
    }
    const float* gs = reinterpret_cast<const float*>(got.data() + sc_off);
    const float* rs = reinterpret_cast<const float*>(ref.data() + sc_off);
    for (size_t i = 0; i < sc_floats; ++i) {
        uint32_t gb = 0, rb = 0;
        std::memcpy(&gb, gs + i, 4);
        std::memcpy(&rb, rs + i, 4);
        if (gb != rb) {
            std::fprintf(stderr,
                         "FAIL %s: scale mismatch at idx %zu (blk=%zu row=%zu / rows=%lld sc_ld=%lld): "
                         "got=%.8g (0x%08x) ref=%.8g (0x%08x)\n",
                         tag, i, i / static_cast<size_t>(sc_ld), i % static_cast<size_t>(sc_ld),
                         (long long) rows, (long long) sc_ld, gs[i], gb, rs[i], rb);
            std::exit(1);
        }
    }
}

void verify_f32_bit_exact(const std::vector<float>& got, const std::vector<float>& ref, const char* tag) {
    if (got.size() != ref.size()) fail("verify_f32_bit_exact: size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t gb = 0, rb = 0;
        std::memcpy(&gb, &got[i], 4);
        std::memcpy(&rb, &ref[i], 4);
        if (gb != rb) {
            std::fprintf(stderr, "FAIL %s: float mismatch at idx %zu: got=%.8g (0x%08x) ref=%.8g (0x%08x)\n",
                         tag, i, got[i], gb, ref[i], rb);
            std::exit(1);
        }
    }
}

// ============================================================================
// Test 1: Policy env parser + default-OFF + override
// ============================================================================
void test_policy() {
    static_assert(!parse_prefill_q8_fuse_env(nullptr), "null -> false");
    static_assert(!parse_prefill_q8_fuse_env(""), "empty -> false");
    static_assert(!parse_prefill_q8_fuse_env("0"), "0 -> false");
    static_assert(!parse_prefill_q8_fuse_env("false"), "false -> false");
    static_assert(!parse_prefill_q8_fuse_env("off"), "off -> false");
    static_assert(!parse_prefill_q8_fuse_env("no"), "no -> false");
    static_assert(!parse_prefill_q8_fuse_env("2"), "2 -> false");
    static_assert(!parse_prefill_q8_fuse_env("1 "), "trailing space -> false");
    static_assert(parse_prefill_q8_fuse_env("1"), "1 -> true");
    static_assert(parse_prefill_q8_fuse_env("true"), "true -> true");
    static_assert(parse_prefill_q8_fuse_env("TRUE"), "TRUE -> true");
    static_assert(parse_prefill_q8_fuse_env("on"), "on -> true");
    static_assert(parse_prefill_q8_fuse_env("On"), "On -> true");
    static_assert(parse_prefill_q8_fuse_env("yes"), "yes -> true");
    static_assert(parse_prefill_q8_fuse_env("YeS"), "YeS -> true");

    const char* env_v = std::getenv("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P");
    if (!env_v || !env_v[0]) {
        if (prefill_q8_fuse_enabled()) fail("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P must default OFF");
    }
    prefill_q8_fuse_override(1);
    if (!prefill_q8_fuse_enabled()) fail("prefill_q8_fuse_override(1) did not enable");
    prefill_q8_fuse_override(0);
    if (prefill_q8_fuse_enabled()) fail("prefill_q8_fuse_override(0) did not disable");
    prefill_q8_fuse_override(-1);
    std::printf("[PASS] test_policy\n");
}

// ============================================================================
// Test 2: 3C q4_swiglu_clamp_q8_planes vs swiglu_clamp + quantize_f32
// ============================================================================
void test_swiglu_clamp_q8_planes(std::mt19937& rng, cudaStream_t st) {
    const int row_cases[] = {1, 17, 129, 256, 512};
    const int col_cases[] = {128, 512, 1024};
    const float clamp_cases[] = {7.0f, 0.5f, std::numeric_limits<float>::infinity()};

    for (int rows : row_cases) {
        for (int cols : col_cases) {
            const size_t n_elem = static_cast<size_t>(rows) * static_cast<size_t>(cols);
            const size_t act_b = prefill_q8::act_bytes(rows, cols);
            auto h_gate = make_randn(n_elem + 4u, rng, 3.5f);
            auto h_up = make_randn(n_elem + 4u, rng, 3.5f);
            // Inject an all-zero block to verify amax == 0 handling.
            if (n_elem >= 64u) {
                for (int i = 0; i < 32; ++i) {
                    h_gate[32 + i] = 0.0f;
                    h_up[32 + i] = 0.0f;
                }
            }
            float* d_gate = d_upload(h_gate);
            float* d_up = d_upload(h_up);
            float* d_h = d_alloc<float>(n_elem);
            uint8_t* d_ref = d_alloc<uint8_t>(act_b);
            uint8_t* d_got = d_alloc<uint8_t>(act_b);

            for (float lim : clamp_cases) {
                for (int align_off : {0, 1}) {
                    if (align_off == 1 && (rows > 129 || cols > 512)) continue;
                    ck(cudaMemsetAsync(d_ref, 0xA5, act_b, st), "poison ref");
                    ck(cudaMemsetAsync(d_got, 0xA5, act_b, st), "poison got");

                    swiglu_clamp(d_gate + align_off, d_up + align_off, d_h, static_cast<int>(n_elem), lim, st);
                    prefill_q8::quantize_f32(d_h, rows, cols, cols, d_ref, st);
                    q4_swiglu_clamp_q8_planes(d_gate + align_off, d_up + align_off, d_got, cols, rows, lim, st);
                    ck(cudaStreamSynchronize(st), "sync swiglu q8p");

                    char tag[128];
                    std::snprintf(tag, sizeof(tag), "swiglu_q8p rows=%d cols=%d lim=%.2g align=%d",
                                  rows, cols, lim, align_off);
                    verify_q8_act_bit_exact(d_download(d_got, act_b), d_download(d_ref, act_b), rows, cols, tag);
                }
            }
            cudaFree(d_gate);
            cudaFree(d_up);
            cudaFree(d_h);
            cudaFree(d_ref);
            cudaFree(d_got);
        }
    }
    std::printf("[PASS] test_swiglu_clamp_q8_planes (0-ULP bitwise across aligned/unaligned, odd/even rows, finite/inf clamp)\n");
}

// ============================================================================
// Test 3: 3A q4_gdn_prompt_fused_q8p vs q4_gdn_prompt_fused + quantize_f32
// ============================================================================
void test_gdn_prompt_fused_q8p(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    constexpr float eps = 1e-6f;
    q4_gdn_prompt_override(1);

    for (int v_heads : {32, 48}) {
        const int d_inner = v_heads * s_dim;
        const int conv_dim = 2 * k_heads * s_dim + d_inner;
        const auto h_cw = make_randn(static_cast<size_t>(conv_dim) * 4u, rng, 0.25f);
        const auto h_dt = make_randn(static_cast<size_t>(v_heads), rng, 0.5f);
        auto h_a = make_randn(static_cast<size_t>(v_heads), rng, 0.2f);
        for (float& x : h_a) x = -std::fabs(x) - 0.1f;
        const auto h_on = make_randn(static_cast<size_t>(s_dim), rng, 0.8f);

        float* d_cw = d_upload(h_cw);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_on);

        for (bool sigmoid_gate : {true, false}) {
            for (int rows : {17, 128, 131}) {
                const int qkv_stride = conv_dim + d_inner;
                const int ab_stride = 2 * v_heads;
                const auto h_qg = make_randn(static_cast<size_t>(rows) * qkv_stride, rng, 0.5f);
                const auto h_ba = make_randn(static_cast<size_t>(rows) * ab_stride, rng, 0.4f);
                const auto h_hist0 = make_randn(static_cast<size_t>(conv_dim) * 3u, rng, 0.2f);
                const auto h_state0 = make_randn(static_cast<size_t>(v_heads) * s_dim * s_dim, rng, 0.05f);

                const size_t wbytes = q4_gdn_prompt_work_bytes(rows, v_heads);
                const size_t act_b = prefill_q8::act_bytes(rows, d_inner);

                float* d_qg = d_upload(h_qg);
                float* d_ba = d_upload(h_ba);
                float* d_hist_ref = d_upload(h_hist0);
                float* d_state_ref = d_upload(h_state0);
                float* d_hist_got = d_upload(h_hist0);
                float* d_state_got = d_upload(h_state0);
                float* d_gate_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                float* d_beta_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                float* d_work = d_alloc<float>((wbytes + sizeof(float) - 1u) / sizeof(float));
                float* d_out_ref = d_alloc<float>(static_cast<size_t>(rows) * d_inner);
                uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
                uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

                ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref");
                ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison act_got");

                if (!q4_gdn_prompt_fused(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                         d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_ref, d_dt, d_a,
                                         d_state_ref, d_on, d_out_ref, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                         s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused returned false");
                }
                prefill_q8::quantize_f32(d_out_ref, rows, d_inner, d_inner, d_act_ref, st);

                if (!q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                             d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                             d_state_got, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                             s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p returned false");
                }
                ck(cudaStreamSynchronize(st), "sync gdn q8p");

                char tag[128];
                std::snprintf(tag, sizeof(tag), "gdn_q8p hv=%d sig=%d rows=%d", v_heads, (int) sigmoid_gate, rows);
                verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, d_inner, tag);
                verify_f32_bit_exact(d_download(d_hist_got, h_hist0.size()),
                                     d_download(d_hist_ref, h_hist0.size()), tag);
                verify_f32_bit_exact(d_download(d_state_got, h_state0.size()),
                                     d_download(d_state_ref, h_state0.size()), tag);

                // Fail-closed checks: null q8p_act, misaligned q8p_act, rows < 16 must return false without launch.
                if (q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                            d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                            d_state_got, d_on, nullptr, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                            s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p accepted nullptr q8p_act");
                }
                if (q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                            d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                            d_state_got, d_on, d_act_got + 4, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                            s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p accepted misaligned q8p_act");
                }
                if (q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                            d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                            d_state_got, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                            s_dim, v_heads, k_heads, 0, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p accepted rows <= 0");
                }
                if (q4_gdn_prompt_fused_q8p(d_qg, qkv_stride, d_qg + conv_dim, qkv_stride,
                                            d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                            d_state_got, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, 0,
                                            s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p accepted undersized work_bytes");
                }

                cudaFree(d_qg);
                cudaFree(d_ba);
                cudaFree(d_hist_ref);
                cudaFree(d_state_ref);
                cudaFree(d_hist_got);
                cudaFree(d_state_got);
                cudaFree(d_gate_tmp);
                cudaFree(d_beta_tmp);
                cudaFree(d_work);
                cudaFree(d_out_ref);
                cudaFree(d_act_ref);
                cudaFree(d_act_got);
            }
        }
        cudaFree(d_cw);
        cudaFree(d_dt);
        cudaFree(d_a);
        cudaFree(d_on);
    }
    q4_gdn_prompt_override(-1);
    std::printf("[PASS] test_gdn_prompt_fused_q8p (0-ULP bitwise HV=32/48, sigmoid+SiLU, odd/even rows, fail-closed)\n");
}

// ============================================================================
// Test 4: 3B prompt_attn_pair_{q8,nvfp4} direct q8p_act + quantize_f32_slice tail fallback
// ============================================================================
void test_qsa_pair_q8p(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = 16;   // G = 8
    constexpr int hq = n_head * dim;
    constexpr int kv_rows = 512;
    constexpr int sel_cap = 160;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));

    // Populate both Q8_0 and NVFP4 KV pools from the same FP32 K/V.
    const size_t kv_elems = static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv * dim);
    const auto h_kf = make_randn(kv_elems, rng, 0.7f);
    const auto h_vf = make_randn(kv_elems, rng, 0.6f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    const size_t rs_q8 = static_cast<size_t>(n_kv * dim);
    int8_t* d_kq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows) * rs_q8);
    uint16_t* d_kq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows) * (rs_q8 >> 5));
    int8_t* d_vq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows) * rs_q8);
    uint16_t* d_vq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows) * (rs_q8 >> 5));
    store_q8(d_kf, d_kq8_c, d_kq8_s, static_cast<int>(rs_q8), 0, kv_rows, st);
    store_q8(d_vf, d_vq8_c, d_vq8_s, static_cast<int>(rs_q8), 0, kv_rows, st);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8};

    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_knv4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * nv4_row_b);
    uint8_t* d_vnv4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * nv4_row_b);
    q4_kv_store_nvfp4(d_kf, d_vf, d_knv4, d_vnv4, n_kv, dim, 0, kv_rows, st, 0);
    ck(cudaStreamSynchronize(st), "sync kv pools");

    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);
    q4_qsa_pair_q8_override(1);
    q4_qsa_pair_nvfp4_override(1);

    for (bool use_nvfp4 : {false, true}) {
        // Case A: single full chunk (rows=128) + Case B: multi-chunk with odd m=1 tail (total_rows=131: 64 + 66 + 1)
        const std::vector<std::vector<int>> chunk_plans = {{128}, {64, 66, 1}};
        for (const auto& plan : chunk_plans) {
            const int total_rows = std::accumulate(plan.begin(), plan.end(), 0);
            const auto h_q = make_randn(static_cast<size_t>(total_rows) * hq, rng, 0.8f);
            const auto h_qg = make_randn(static_cast<size_t>(total_rows) * (2 * hq), rng, 1.0f);

            // Strictly ascending selected indices per row with high neighbor overlap.
            std::vector<int32_t> h_sel_ids(static_cast<size_t>(total_rows) * sel_cap, 0);
            std::vector<int32_t> h_sel_cnt(static_cast<size_t>(total_rows), 0);
            for (int r = 0; r < total_rows; ++r) {
                const int cnt = 48 + (r % 97);
                h_sel_cnt[r] = cnt;
                std::vector<int32_t> pool(kv_rows);
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(static_cast<size_t>(cnt));
                std::sort(pool.begin(), pool.end());
                std::memcpy(&h_sel_ids[static_cast<size_t>(r) * sel_cap], pool.data(),
                            static_cast<size_t>(cnt) * sizeof(int32_t));
            }

            float* d_q = d_upload(h_q);
            float* d_qg = d_upload(h_qg);
            int32_t* d_sel_ids = d_upload(h_sel_ids);
            int32_t* d_sel_cnt = d_upload(h_sel_cnt);
            float* d_att_ref = d_alloc<float>(static_cast<size_t>(total_rows) * hq);
            float* d_att_tmp = d_alloc<float>(static_cast<size_t>(total_rows) * hq);
            float* d_part = d_alloc<float>(static_cast<size_t>(total_rows) * 1024u);
            const size_t act_b = prefill_q8::act_bytes(total_rows, hq);
            uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
            uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

            ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison qsa ref");
            ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison qsa got");

            // Reference: chunk-matched attend into d_att_ref, then quantize_f32 over all total_rows.
            // Note: run the exact same chunk boundaries so pair grouping (q0, q1) matches 1-to-1!
            int off = 0;
            for (int m : plan) {
                const bool ok_ref = use_nvfp4
                    ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_att_ref + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows)
                    : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                       nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_att_ref + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows);
                if (!ok_ref) fail("QSA reference attend_v3 returned false");
                off += m;
            }
            prefill_q8::quantize_f32(d_att_ref, total_rows, hq, hq, d_act_ref, st);

            // Direct q8p_act path (matching Qwen4::attn chunk loop, incl. m==1 tail fallback via quantize_f32_slice).
            off = 0;
            for (int m : plan) {
                const bool ok_q8p = use_nvfp4
                    ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, nullptr, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, d_act_got, total_rows, off)
                    : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                       nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, nullptr, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, d_act_got, total_rows, off);
                if (m >= 2 && !ok_q8p) fail("QSA pair q8p_act returned false on m >= 2");
                if (m < 2 && ok_q8p) fail("QSA pair q8p_act must fail closed on m < 2");
                if (!ok_q8p) {
                    float* out_sub = d_att_tmp + static_cast<size_t>(off) * hq;
                    const bool ok_fb = use_nvfp4
                        ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                           d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, out_sub, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows)
                        : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                           nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, out_sub, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows);
                    if (!ok_fb) fail("QSA tail fallback attend_v3 returned false");
                    prefill_q8::quantize_f32_slice(out_sub, m, off, total_rows, hq, hq, d_act_got, st);
                }
                off += m;
            }
            prefill_q8::zero_act_scale_tail(d_act_got, total_rows, hq, st);
            ck(cudaStreamSynchronize(st), "sync qsa q8p");

            char tag[128];
            std::snprintf(tag, sizeof(tag), "qsa_pair_q8p fmt=%s total_rows=%d",
                          use_nvfp4 ? "nvfp4" : "q8", total_rows);
            verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), total_rows, hq, tag);

            // Fail-closed guards: sel_sorted=false, qg=nullptr, out-of-bounds q8p_row_off must return false.
            const bool bad_unsorted = use_nvfp4
                ? q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_knv4, d_vnv4, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   d_qg, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/false, d_act_got, total_rows, 0)
                : q4_qsa_attend_v3(d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   d_qg, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/false, d_act_got, total_rows, 0);
            if (bad_unsorted) fail("QSA pair q8p_act accepted sel_sorted=false");

            const bool bad_nogate = use_nvfp4
                ? q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_knv4, d_vnv4, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   nullptr, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/true, d_act_got, total_rows, 0)
                : q4_qsa_attend_v3(d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   nullptr, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/true, d_act_got, total_rows, 0);
            if (bad_nogate) fail("QSA pair q8p_act accepted qg=nullptr");

            const bool bad_bounds = use_nvfp4
                ? q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_knv4, d_vnv4, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   d_qg, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/true, d_act_got, total_rows, total_rows - 2)
                : q4_qsa_attend_v3(d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_sel_ids, sel_cap,
                                   d_sel_cnt, nullptr, d_part, 1024u, dim, n_head, n_kv, 4, scale, 0, st,
                                   d_qg, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                   , nullptr
#endif
                                   , /*sel_sorted=*/true, d_act_got, total_rows, total_rows - 2);
            if (bad_bounds) fail("QSA pair q8p_act accepted out-of-bounds q8p_row_off");

            cudaFree(d_q);
            cudaFree(d_qg);
            cudaFree(d_sel_ids);
            cudaFree(d_sel_cnt);
            cudaFree(d_att_ref);
            cudaFree(d_att_tmp);
            cudaFree(d_part);
            cudaFree(d_act_ref);
            cudaFree(d_act_got);
        }
    }

    q4_qsa_v3_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_pair_q8_override(-1);
    q4_qsa_pair_nvfp4_override(-1);

    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_kq8_c);
    cudaFree(d_kq8_s);
    cudaFree(d_vq8_c);
    cudaFree(d_vq8_s);
    cudaFree(d_knv4);
    cudaFree(d_vnv4);
    std::printf("[PASS] test_qsa_pair_q8p (0-ULP bitwise Q8 & NVFP4, multi-chunk + odd tail fallback, fail-closed)\n");
}

// ============================================================================
// Test 5: 3D prefill_q8::gemm & gemm_q8_0 with row_gate vs gemm + mul_sigmoid
// ============================================================================
void test_gemm_row_gate(std::mt19937& rng, cudaStream_t st) {
    constexpr int w_rows = 256;
    constexpr int w_cols = 512;
    const auto h_wf = make_randn(static_cast<size_t>(w_rows) * w_cols, rng, 0.7f);
    std::vector<BlockQ8_0> h_q80;
    make_q8_0(h_wf, w_rows, w_cols, h_q80);

    const size_t planes_b = prefill_q8::q8_planes_bytes(w_rows, w_cols);
    const size_t sc_b = prefill_q8::scale_plane_bytes(w_rows, w_cols);
    void* d_q80 = d_upload(h_q80);
    uint8_t* d_planes = d_alloc<uint8_t>(planes_b);
    uint16_t* d_sc_t = d_alloc<uint16_t>(sc_b / sizeof(uint16_t));
    prefill_q8::repack_q8_0_to_planes(d_q80, w_rows, w_cols, d_planes, st);
    prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_planes, w_rows, w_cols), w_rows, w_cols, d_sc_t, st);

    for (int ntok : {131, 256}) {
        const auto h_x = make_randn(static_cast<size_t>(ntok) * w_cols, rng, 0.8f);
        const auto h_rg = make_randn(static_cast<size_t>(ntok), rng, 2.0f);
        float* d_x = d_upload(h_x);
        float* d_rg = d_upload(h_rg);
        uint8_t* d_act = d_alloc<uint8_t>(prefill_q8::act_bytes(ntok, w_cols));
        float* d_ref = d_alloc<float>(static_cast<size_t>(ntok) * w_rows);
        float* d_got = d_alloc<float>(static_cast<size_t>(ntok) * w_rows);
        prefill_q8::quantize_f32(d_x, ntok, w_cols, w_cols, d_act, st);

        for (float out_scale : {1.0f, 0.375f}) {
            for (int tile_mode = 0; tile_mode < 3; ++tile_mode) {
                if (tile_mode == 0) {
                    prefill_q8::set_tile_hint(prefill_q8::TileHint::Tile64);
                    prefill_q8::q8_tma_bk64_override(0);
                } else if (tile_mode == 1) {
                    prefill_q8::set_tile_hint(prefill_q8::TileHint::Tile128);
                    prefill_q8::q8_tma_bk64_override(0);
                } else {
                    prefill_q8::set_tile_hint(prefill_q8::TileHint::Tile128);
                    prefill_q8::q8_tma_bk64_override(1);
                }

                // 5a: q8_planes prefill_q8::gemm
                if (!prefill_q8::gemm(reinterpret_cast<const int8_t*>(d_planes), d_sc_t, w_rows, w_cols,
                                      d_act, ntok, d_ref, w_rows, prefill_q8::Epilogue::Store, st, out_scale)) {
                    fail("prefill_q8::gemm (ref) returned false");
                }
                mul_sigmoid(d_ref, d_rg, w_rows, ntok, 1, true, st);
                if (!prefill_q8::gemm(reinterpret_cast<const int8_t*>(d_planes), d_sc_t, w_rows, w_cols,
                                      d_act, ntok, d_got, w_rows, prefill_q8::Epilogue::Store, st, out_scale, d_rg)) {
                    fail("prefill_q8::gemm (row_gate) returned false");
                }
                ck(cudaStreamSynchronize(st), "sync gemm row_gate");
                char tag[128];
                std::snprintf(tag, sizeof(tag), "gemm_row_gate ntok=%d sc=%.3f mode=%d", ntok, out_scale, tile_mode);
                verify_f32_bit_exact(d_download(d_got, static_cast<size_t>(ntok) * w_rows),
                                     d_download(d_ref, static_cast<size_t>(ntok) * w_rows), tag);

                // 5b: direct Q8_0 prefill_q8::gemm_q8_0
                if (tile_mode < 2) {
                    if (!prefill_q8::gemm_q8_0(d_q80, w_rows, w_cols, d_act, ntok, d_ref, w_rows,
                                               prefill_q8::Epilogue::Store, st, out_scale)) {
                        fail("prefill_q8::gemm_q8_0 (ref) returned false");
                    }
                    mul_sigmoid(d_ref, d_rg, w_rows, ntok, 1, true, st);
                    if (!prefill_q8::gemm_q8_0(d_q80, w_rows, w_cols, d_act, ntok, d_got, w_rows,
                                               prefill_q8::Epilogue::Store, st, out_scale, d_rg)) {
                        fail("prefill_q8::gemm_q8_0 (row_gate) returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync gemm_q8_0 row_gate");
                    std::snprintf(tag, sizeof(tag), "gemm_q8_0_row_gate ntok=%d sc=%.3f mode=%d",
                                  ntok, out_scale, tile_mode);
                    verify_f32_bit_exact(d_download(d_got, static_cast<size_t>(ntok) * w_rows),
                                         d_download(d_ref, static_cast<size_t>(ntok) * w_rows), tag);
                }
            }
        }
        cudaFree(d_x);
        cudaFree(d_rg);
        cudaFree(d_act);
        cudaFree(d_ref);
        cudaFree(d_got);
    }

    prefill_q8::set_tile_hint(prefill_q8::TileHint::Auto);
    prefill_q8::q8_tma_bk64_override(-1);
    cudaFree(d_q80);
    cudaFree(d_planes);
    cudaFree(d_sc_t);
    std::printf("[PASS] test_gemm_row_gate (0-ULP bitwise Tile64, Tile128 TMA, BK64 TMA, q8_planes + Q8_0)\n");
}

// ============================================================================
// Test 6: 3F DenseTc pre-transposed static q8_planes scales vs dynamic transpose
// ============================================================================
void test_dense_tc_pretransposed_scales(std::mt19937& rng, cudaStream_t st) {
    constexpr int ntok = 160;
    constexpr int n_in = 512;
    constexpr int n_out0 = 256;
    constexpr int n_out1 = 384;

    std::vector<BlockQ8_0> h_q80_0, h_q80_1;
    make_q8_0(make_randn(static_cast<size_t>(n_out0) * n_in, rng, 0.7f), n_out0, n_in, h_q80_0);
    make_q8_0(make_randn(static_cast<size_t>(n_out1) * n_in, rng, 0.7f), n_out1, n_in, h_q80_1);

    void* d_q80_0 = d_upload(h_q80_0);
    void* d_q80_1 = d_upload(h_q80_1);
    uint8_t* d_p0 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out0, n_in));
    uint8_t* d_p1 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out1, n_in));
    prefill_q8::repack_q8_0_to_planes(d_q80_0, n_out0, n_in, d_p0, st);
    prefill_q8::repack_q8_0_to_planes(d_q80_1, n_out1, n_in, d_p1, st);

    const size_t sc0_b = prefill_q8::scale_plane_bytes(n_out0, n_in);
    const size_t sc1_b = prefill_q8::scale_plane_bytes(n_out1, n_in);
    const size_t off1 = (sc0_b + 15u) & ~size_t(15u);
    uint8_t* d_pre_buf = d_alloc<uint8_t>(off1 + sc1_b);
    uint16_t* d_sc0 = reinterpret_cast<uint16_t*>(d_pre_buf);
    uint16_t* d_sc1 = reinterpret_cast<uint16_t*>(d_pre_buf + off1);
    prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_p0, n_out0, n_in), n_out0, n_in, d_sc0, st);
    prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_p1, n_out1, n_in), n_out1, n_in, d_sc1, st);

    float* d_x = d_upload(make_randn(static_cast<size_t>(ntok) * n_in, rng, 0.8f));
    float* d_rg = d_upload(make_randn(static_cast<size_t>(ntok), rng, 1.5f));
    float* d_y0_ref = d_alloc<float>(static_cast<size_t>(ntok) * n_out0);
    float* d_y1_ref = d_alloc<float>(static_cast<size_t>(ntok) * n_out1);
    float* d_y0_got = d_alloc<float>(static_cast<size_t>(ntok) * n_out0);
    float* d_y1_got = d_alloc<float>(static_cast<size_t>(ntok) * n_out1);

    DenseTc dtc_ref(false);
    DenseTc dtc_pre(false);
    if (!dtc_ref.supported(static_cast<int>(prefill_q8::kTypeQ8Planes), n_in, n_out0, ntok) ||
        !dtc_pre.supported(static_cast<int>(prefill_q8::kTypeQ8Planes), n_in, n_out0, ntok)) {
        fail("DenseTc unavailable on SM80+ GPU");
    }

    if (dtc_pre.has_pretransposed_scale(d_p0)) fail("unexpected pretransposed scale before register");
    dtc_pre.register_pretransposed_scale(d_p0, d_sc0);
    dtc_pre.register_pretransposed_scale(d_p1, d_sc1);
    if (!dtc_pre.has_pretransposed_scale(d_p0) || !dtc_pre.has_pretransposed_scale(d_p1)) {
        fail("has_pretransposed_scale false after register");
    }

    // 6a: mul_q8_planes_multi (2 segments)
    const void* ws[2] = {d_p0, d_p1};
    const float scs[2] = {1.0f, 0.5f};
    const int outs[2] = {n_out0, n_out1};
    float* ys_ref[2] = {d_y0_ref, d_y1_ref};
    float* ys_got[2] = {d_y0_got, d_y1_got};
    if (!dtc_ref.mul_q8_planes_multi(ws, scs, outs, ys_ref, 2, n_in, d_x, ntok, st)) {
        fail("dtc_ref.mul_q8_planes_multi failed");
    }
    if (!dtc_pre.mul_q8_planes_multi(ws, scs, outs, ys_got, 2, n_in, d_x, ntok, st)) {
        fail("dtc_pre.mul_q8_planes_multi failed");
    }
    ck(cudaStreamSynchronize(st), "sync mul_q8_planes_multi");
    verify_f32_bit_exact(d_download(d_y0_got, static_cast<size_t>(ntok) * n_out0),
                         d_download(d_y0_ref, static_cast<size_t>(ntok) * n_out0), "pre_scale multi seg0");
    verify_f32_bit_exact(d_download(d_y1_got, static_cast<size_t>(ntok) * n_out1),
                         d_download(d_y1_ref, static_cast<size_t>(ntok) * n_out1), "pre_scale multi seg1");

    // 6b: prepare_q8_act(..., max_planes_n_out=0) + mul_q8_prepared(..., row_gate) with pre-transposed scale
    void* act_ref = dtc_ref.prepare_q8_act(ntok, n_in, n_out0, st);
    void* act_pre = dtc_pre.prepare_q8_act(ntok, n_in, 0, st);
    if (!act_ref || !act_pre) fail("prepare_q8_act returned nullptr");
    prefill_q8::quantize_f32(d_x, ntok, n_in, n_in, act_ref, st);
    prefill_q8::quantize_f32(d_x, ntok, n_in, n_in, act_pre, st);
    if (!dtc_ref.mul_q8_prepared(static_cast<int>(prefill_q8::kTypeQ8Planes), d_p0, 1.0f, n_in, n_out0,
                                 d_y0_ref, ntok, st, d_rg)) {
        fail("dtc_ref.mul_q8_prepared failed");
    }
    if (!dtc_pre.mul_q8_prepared(static_cast<int>(prefill_q8::kTypeQ8Planes), d_p0, 1.0f, n_in, n_out0,
                                 d_y0_got, ntok, st, d_rg)) {
        fail("dtc_pre.mul_q8_prepared (pre-transposed, max_planes_n_out=0) failed");
    }
    ck(cudaStreamSynchronize(st), "sync mul_q8_prepared");
    verify_f32_bit_exact(d_download(d_y0_got, static_cast<size_t>(ntok) * n_out0),
                         d_download(d_y0_ref, static_cast<size_t>(ntok) * n_out0), "pre_scale prepared+row_gate");

    dtc_pre.clear_pretransposed_scales();
    if (dtc_pre.has_pretransposed_scale(d_p0)) fail("clear_pretransposed_scales did not clear map");

    cudaFree(d_q80_0);
    cudaFree(d_q80_1);
    cudaFree(d_p0);
    cudaFree(d_p1);
    cudaFree(d_pre_buf);
    cudaFree(d_x);
    cudaFree(d_rg);
    cudaFree(d_y0_ref);
    cudaFree(d_y1_ref);
    cudaFree(d_y0_got);
    cudaFree(d_y1_got);
    std::printf("[PASS] test_dense_tc_pretransposed_scales (0-ULP bitwise multi + prepared+row_gate + lifecycle)\n");
}

// ============================================================================
// Test 7: 3H q4_gr_up_mean_tc_q8p (WRITE_MIXED=true/false) + DenseTc::q8_act_epoch + mul_q8_planes_multi_prepared
// ============================================================================
uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void test_gr_up_mean_tc_q8p(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int k = 256;
    const int row_cases[] = {1, 17, 129, 256, 512};

    const auto h_wup_f = make_randn(static_cast<size_t>(hc * n_embd) * k, rng, 0.25f);
    std::vector<uint16_t> h_wup(h_wup_f.size());
    for (size_t i = 0; i < h_wup_f.size(); ++i) h_wup[i] = f32_to_bf16_rne(h_wup_f[i]);
    const auto h_wnorm = make_randn(static_cast<size_t>(hc * n_embd), rng, 0.9f);

    uint16_t* d_wup = d_upload(h_wup);
    float* d_wnorm = d_upload(h_wnorm);

    for (int rows : row_cases) {
        const auto h_lo_f = make_randn(static_cast<size_t>(rows) * k, rng, 0.4f);
        std::vector<uint16_t> h_lo(h_lo_f.size());
        for (size_t i = 0; i < h_lo_f.size(); ++i) h_lo[i] = f32_to_bf16_rne(h_lo_f[i]);
        auto h_r = make_randn(static_cast<size_t>(rows) * hc * n_embd, rng, 0.8f);
        // Zero one full 32-element block across all 4 streams to cover amax == 0.
        if (rows >= 1) {
            for (int c = 0; c < hc; ++c) {
                for (int d = 0; d < 32; ++d) h_r[static_cast<size_t>(c) * n_embd + 64 + d] = 0.0f;
            }
        }
        auto h_rs = make_randn(static_cast<size_t>(rows) * hc, rng, 0.3f);
        for (float& x : h_rs) x = std::fabs(x) + 0.1f;

        uint16_t* d_lo = d_upload(h_lo);
        float* d_r = d_upload(h_r);
        float* d_rs = d_upload(h_rs);

        const size_t mix_elems = static_cast<size_t>(rows) * n_embd;
        const size_t act_b = prefill_q8::act_bytes(rows, n_embd);
        float* d_mix_ref = d_alloc<float>(mix_elems);
        float* d_mix_got = d_alloc<float>(mix_elems + 4u);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_nomix = d_alloc<uint8_t>(act_b);

        ck(cudaMemsetAsync(d_mix_ref, 0xA5, mix_elems * sizeof(float), st), "poison mix_ref");
        ck(cudaMemsetAsync(d_mix_got, 0xA5, (mix_elems + 4u) * sizeof(float), st), "poison mix_got");
        ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref");
        ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison act_got");
        ck(cudaMemsetAsync(d_act_nomix, 0xA5, act_b, st), "poison act_nomix");

        if (!q4_gr_up_mean_tc(d_lo, d_wup, d_r, d_rs, d_wnorm, d_mix_ref, nullptr, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc ref returned false");
        }
        prefill_q8::quantize_f32(d_mix_ref, rows, n_embd, n_embd, d_act_ref, st);

        if (!q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, d_mix_got, d_act_got, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p(WRITE_MIXED=true) returned false");
        }
        if (!q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, nullptr, d_act_nomix, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p(WRITE_MIXED=false) returned false");
        }
        ck(cudaStreamSynchronize(st), "sync gr_up_mean_tc_q8p");

        char tag[128];
        std::snprintf(tag, sizeof(tag), "gr_up_mean_tc_q8p(mixed) rows=%d", rows);
        verify_f32_bit_exact(d_download(d_mix_got, mix_elems), d_download(d_mix_ref, mix_elems), tag);
        verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, n_embd, tag);
        std::snprintf(tag, sizeof(tag), "gr_up_mean_tc_q8p(nomix) rows=%d", rows);
        verify_q8_act_bit_exact(d_download(d_act_nomix, act_b), d_download(d_act_ref, act_b), rows, n_embd, tag);

        // Fail-closed validation (null q8p_out, misaligned q8p_out, misaligned mixed, bad hc, bad n).
        if (q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, d_mix_got, nullptr, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p accepted nullptr q8p_out");
        }
        if (q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, d_mix_got, d_act_got + 4, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p accepted misaligned q8p_out");
        }
        if (q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, d_mix_got + 1, d_act_got, rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p accepted misaligned mixed");
        }
        if (q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, nullptr, d_act_got, rows, n_embd, 2, k, st)) {
            fail("q4_gr_up_mean_tc_q8p accepted hc != 4");
        }
        if (q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, nullptr, d_act_got, 0, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p accepted rows <= 0");
        }

        // End-to-end DenseTc::q8_act_epoch + mul_q8_planes_multi_prepared (both dynamic & pre-transposed scales).
        if (rows == 129) {
            constexpr int n_out0 = 256;
            constexpr int n_out1 = 128;
            std::vector<BlockQ8_0> h_q0, h_q1;
            make_q8_0(make_randn(static_cast<size_t>(n_out0) * n_embd, rng, 0.7f), n_out0, n_embd, h_q0);
            make_q8_0(make_randn(static_cast<size_t>(n_out1) * n_embd, rng, 0.7f), n_out1, n_embd, h_q1);
            void* d_q0 = d_upload(h_q0);
            void* d_q1 = d_upload(h_q1);
            uint8_t* d_p0 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out0, n_embd));
            uint8_t* d_p1 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out1, n_embd));
            prefill_q8::repack_q8_0_to_planes(d_q0, n_out0, n_embd, d_p0, st);
            prefill_q8::repack_q8_0_to_planes(d_q1, n_out1, n_embd, d_p1, st);
            uint16_t* d_sc0 = d_alloc<uint16_t>(prefill_q8::scale_plane_bytes(n_out0, n_embd) / sizeof(uint16_t));
            uint16_t* d_sc1 = d_alloc<uint16_t>(prefill_q8::scale_plane_bytes(n_out1, n_embd) / sizeof(uint16_t));
            prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_p0, n_out0, n_embd), n_out0, n_embd, d_sc0, st);
            prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(d_p1, n_out1, n_embd), n_out1, n_embd, d_sc1, st);

            float* d_y0_ref = d_alloc<float>(static_cast<size_t>(rows) * n_out0);
            float* d_y1_ref = d_alloc<float>(static_cast<size_t>(rows) * n_out1);
            float* d_y0_got = d_alloc<float>(static_cast<size_t>(rows) * n_out0);
            float* d_y1_got = d_alloc<float>(static_cast<size_t>(rows) * n_out1);
            const void* ws[2] = {d_p0, d_p1};
            const float scs[2] = {1.0f, 0.75f};
            const int outs[2] = {n_out0, n_out1};
            float* ys_ref[2] = {d_y0_ref, d_y1_ref};
            float* ys_got[2] = {d_y0_got, d_y1_got};

            DenseTc dtc(false);
            if (!dtc.mul_q8_planes_multi(ws, scs, outs, ys_ref, 2, n_embd, d_mix_ref, rows, st)) {
                fail("dtc.mul_q8_planes_multi ref failed");
            }
            const uint64_t ep_before = dtc.q8_act_epoch();
            void* q8_act = dtc.prepare_q8_act(rows, n_embd, 0, st);
            if (!q8_act) fail("dtc.prepare_q8_act failed");
            const uint64_t ep_prep = dtc.q8_act_epoch();
            if (ep_prep <= ep_before) fail("prepare_q8_act did not bump q8_act_epoch");
            if (!q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r, d_rs, d_wnorm, nullptr, q8_act, rows, n_embd, hc, k, st)) {
                fail("q4_gr_up_mean_tc_q8p into dtc.q8_act_ failed");
            }
            // Dynamic scale path (no pre-transposed scales registered yet; lazy ensure_q8_wscale inside prepared call).
            if (!dtc.mul_q8_planes_multi_prepared(ws, scs, outs, ys_got, 2, n_embd, rows, st)) {
                fail("dtc.mul_q8_planes_multi_prepared (dynamic scales) failed");
            }
            if (dtc.q8_act_epoch() != ep_prep) fail("mul_q8_planes_multi_prepared unexpectedly bumped q8_act_epoch");
            ck(cudaStreamSynchronize(st), "sync multi_prepared dyn");
            verify_f32_bit_exact(d_download(d_y0_got, static_cast<size_t>(rows) * n_out0),
                                 d_download(d_y0_ref, static_cast<size_t>(rows) * n_out0), "multi_prepared dyn seg0");
            verify_f32_bit_exact(d_download(d_y1_got, static_cast<size_t>(rows) * n_out1),
                                 d_download(d_y1_ref, static_cast<size_t>(rows) * n_out1), "multi_prepared dyn seg1");

            // Pre-transposed scale path + single-matrix mul_q8_prepared reuse of the SAME epoch.
            dtc.register_pretransposed_scale(d_p0, d_sc0);
            dtc.register_pretransposed_scale(d_p1, d_sc1);
            if (!dtc.mul_q8_planes_multi_prepared(ws, scs, outs, ys_got, 2, n_embd, rows, st)) {
                fail("dtc.mul_q8_planes_multi_prepared (pre-transposed) failed");
            }
            if (dtc.q8_act_epoch() != ep_prep) fail("mul_q8_planes_multi_prepared (pre) bumped q8_act_epoch");
            ck(cudaStreamSynchronize(st), "sync multi_prepared pre");
            verify_f32_bit_exact(d_download(d_y0_got, static_cast<size_t>(rows) * n_out0),
                                 d_download(d_y0_ref, static_cast<size_t>(rows) * n_out0), "multi_prepared pre seg0");
            verify_f32_bit_exact(d_download(d_y1_got, static_cast<size_t>(rows) * n_out1),
                                 d_download(d_y1_ref, static_cast<size_t>(rows) * n_out1), "multi_prepared pre seg1");

            // Verify quantize mutation and release both bump q8_act_epoch.
            if (!dtc.mul_q8_planes_multi(ws, scs, outs, ys_got, 2, n_embd, d_mix_ref, rows, st)) {
                fail("dtc.mul_q8_planes_multi post failed");
            }
            const uint64_t ep_mut = dtc.q8_act_epoch();
            if (ep_mut <= ep_prep) fail("mul_q8_planes_multi did not bump q8_act_epoch");
            dtc.clear_pretransposed_scales();
            dtc.release();
            if (dtc.q8_act_epoch() <= ep_mut) fail("release() did not bump q8_act_epoch");

            cudaFree(d_q0);
            cudaFree(d_q1);
            cudaFree(d_p0);
            cudaFree(d_p1);
            cudaFree(d_sc0);
            cudaFree(d_sc1);
            cudaFree(d_y0_ref);
            cudaFree(d_y1_ref);
            cudaFree(d_y0_got);
            cudaFree(d_y1_got);
        }

        cudaFree(d_lo);
        cudaFree(d_r);
        cudaFree(d_rs);
        cudaFree(d_mix_ref);
        cudaFree(d_mix_got);
        cudaFree(d_act_ref);
        cudaFree(d_act_got);
        cudaFree(d_act_nomix);
    }

    cudaFree(d_wup);
    cudaFree(d_wnorm);
    std::printf("[PASS] test_gr_up_mean_tc_q8p (0-ULP bitwise WRITE_MIXED=true/false, rows=1..512, epoch + multi_prepared)\n");
}

// ============================================================================
// Test 8: 3E DenseTc::mul_bf16_with_shgate parity + fail-closed checks
// ============================================================================
float bf16_to_f32_bits(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_mul_bf16_with_shgate(std::mt19937& rng, cudaStream_t st) {
    constexpr int kTypeBF16 = 30;
    void* blas = blas_create(st);
    if (!blas) fail("blas_create returned nullptr");

    DenseTc dtc(false);
    struct Case {
        int n_in;
        int n_out;
        int rows;
        float sd;
    };
    const Case cases[] = {
        {2048, 256, 33,  0.6f},
        {2048, 256, 129, 1.0f},
        {2048, 256, 256, 2.5f},
        {512,  64,  131, 0.75f},
    };

    double worst_abs = 0.0;
    double worst_rel_l2 = 0.0;

    for (const Case& c : cases) {
        if (!dtc.supported(kTypeBF16, c.n_in, c.n_out, c.rows)) {
            fail("DenseTc::supported(BF16) unexpectedly false on SM80+");
        }
        const auto h_w_router_f = make_randn(static_cast<size_t>(c.n_out) * c.n_in, rng, 0.3f * c.sd);
        std::vector<uint16_t> h_w_router(h_w_router_f.size());
        for (size_t i = 0; i < h_w_router_f.size(); ++i) h_w_router[i] = f32_to_bf16_rne(h_w_router_f[i]);

        const auto h_w_shgate_f = make_randn(static_cast<size_t>(c.n_in), rng, 0.5f * c.sd);
        std::vector<uint16_t> h_w_shgate(static_cast<size_t>(c.n_in));
        for (int k = 0; k < c.n_in; ++k) h_w_shgate[static_cast<size_t>(k)] = f32_to_bf16_rne(h_w_shgate_f[static_cast<size_t>(k)]);

        const auto h_x = make_randn(static_cast<size_t>(c.rows) * c.n_in, rng, c.sd);

        // FP64 reference for sh_gate_inp dot product: y_shgate[t] = sum_k x[t,k] * bf16_to_f32(w_shgate[k])
        std::vector<double> h_sg_ref(static_cast<size_t>(c.rows), 0.0);
        for (int t = 0; t < c.rows; ++t) {
            double acc = 0.0;
            const float* xr = &h_x[static_cast<size_t>(t) * c.n_in];
            for (int k = 0; k < c.n_in; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(bf16_to_f32_bits(h_w_shgate[static_cast<size_t>(k)]));
            }
            h_sg_ref[static_cast<size_t>(t)] = acc;
        }

        uint16_t* d_w_router = d_upload(h_w_router);
        uint16_t* d_w_shgate = d_upload(h_w_shgate);
        float* d_x = d_upload(h_x);
        float* d_y_ref = d_alloc<float>(static_cast<size_t>(c.rows) * c.n_out);
        float* d_y_got = d_alloc<float>(static_cast<size_t>(c.rows) * c.n_out);
        float* d_sg_got = d_alloc<float>(static_cast<size_t>(c.rows));

        ck(cudaMemsetAsync(d_y_ref, 0xA5, static_cast<size_t>(c.rows) * c.n_out * sizeof(float), st), "poison y_ref");
        ck(cudaMemsetAsync(d_y_got, 0xA5, static_cast<size_t>(c.rows) * c.n_out * sizeof(float), st), "poison y_got");
        ck(cudaMemsetAsync(d_sg_got, 0xA5, static_cast<size_t>(c.rows) * sizeof(float), st), "poison sg_got");

        if (!dtc.mul(blas, kTypeBF16, d_w_router, c.n_in, c.n_out, d_x, d_y_ref, c.rows, st)) {
            fail("DenseTc::mul(BF16) ref failed");
        }
        if (!dtc.mul_bf16_with_shgate(blas, d_w_router, c.n_in, c.n_out, d_w_shgate, d_x,
                                      d_y_got, d_sg_got, c.rows, st)) {
            fail("DenseTc::mul_bf16_with_shgate failed");
        }
        ck(cudaStreamSynchronize(st), "sync mul_bf16_with_shgate");

        char tag[128];
        std::snprintf(tag, sizeof(tag), "mul_bf16_with_shgate router (%dx%d n=%d)", c.n_in, c.n_out, c.rows);
        verify_f32_bit_exact(d_download(d_y_got, static_cast<size_t>(c.rows) * c.n_out),
                             d_download(d_y_ref, static_cast<size_t>(c.rows) * c.n_out), tag);

        const auto h_sg_got = d_download(d_sg_got, static_cast<size_t>(c.rows));
        double max_abs = 0.0;
        double err_sq = 0.0;
        double ref_sq = 0.0;
        for (int t = 0; t < c.rows; ++t) {
            const double diff = static_cast<double>(h_sg_got[static_cast<size_t>(t)]) - h_sg_ref[static_cast<size_t>(t)];
            max_abs = std::max(max_abs, std::fabs(diff));
            err_sq += diff * diff;
            ref_sq += h_sg_ref[static_cast<size_t>(t)] * h_sg_ref[static_cast<size_t>(t)];
        }
        const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
        worst_abs = std::max(worst_abs, max_abs);
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        if (rel_l2 > 1e-6 || max_abs > 1e-3) {
            std::fprintf(stderr, "FAIL mul_bf16_with_shgate shgate (%dx%d n=%d): max_abs=%.3e rel_l2=%.3e\n",
                         c.n_in, c.n_out, c.rows, max_abs, rel_l2);
            std::exit(1);
        }

        // Fail-closed checks on the first case.
        if (c.n_in == 2048 && c.rows == 129) {
            if (dtc.mul_bf16_with_shgate(nullptr, d_w_router, c.n_in, c.n_out, d_w_shgate, d_x,
                                         d_y_got, d_sg_got, c.rows, st)) {
                fail("mul_bf16_with_shgate accepted nullptr blas");
            }
            if (dtc.mul_bf16_with_shgate(blas, d_w_router, c.n_in, c.n_out, d_w_shgate, d_x + 1,
                                         d_y_got, d_sg_got, c.rows - 1, st)) {
                fail("mul_bf16_with_shgate accepted misaligned x");
            }
            if (dtc.mul_bf16_with_shgate(blas, d_w_router, c.n_in, c.n_out, d_w_shgate + 1, d_x,
                                         d_y_got, d_sg_got, c.rows, st)) {
                fail("mul_bf16_with_shgate accepted misaligned w_shgate");
            }
            if (dtc.mul_bf16_with_shgate(blas, d_w_router, 260, c.n_out, d_w_shgate, d_x,
                                         d_y_got, d_sg_got, c.rows, st)) {
                fail("mul_bf16_with_shgate accepted n_in % 8 != 0");
            }
            if (dtc.mul_bf16_with_shgate(blas, d_w_router, c.n_in, c.n_out, d_w_shgate, d_x,
                                         d_y_got, d_sg_got, 16, st)) {
                fail("mul_bf16_with_shgate accepted n < 32");
            }
        }

        cudaFree(d_w_router);
        cudaFree(d_w_shgate);
        cudaFree(d_x);
        cudaFree(d_y_ref);
        cudaFree(d_y_got);
        cudaFree(d_sg_got);
    }

    blas_destroy(blas);
    std::printf("[PASS] test_mul_bf16_with_shgate (router 0-ULP bitwise, shgate worst max_abs=%.2e rel_l2=%.2e, fail-closed)\n",
                worst_abs, worst_rel_l2);
}

}  // namespace

int main() {
    test_policy();

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] No CUDA device available\n");
        return 77;
    }
    int major = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "get CC major");
    if (major < 8) {
        std::printf("[SKIP] Requires CUDA SM80+ (found sm_%d)\n", major * 10);
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261229u);

    test_swiglu_clamp_q8_planes(rng, st);
    test_gdn_prompt_fused_q8p(rng, st);
    test_qsa_pair_q8p(rng, st);
    test_gemm_row_gate(rng, st);
    test_dense_tc_pretransposed_scales(rng, st);
    test_gr_up_mean_tc_q8p(rng, st);
    test_mul_bf16_with_shgate(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASS\n");
    return 0;
}
