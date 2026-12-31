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

    // BF16 prefill activation policy checks
    static_assert(kPrefillBf16ActMinTokens == 128, "BF16 prefill activation min token threshold must be 128");
    static_assert(!parse_prefill_bf16_act_env(nullptr), "bf16 null -> false");
    static_assert(!parse_prefill_bf16_act_env(""), "bf16 empty -> false");
    static_assert(!parse_prefill_bf16_act_env("0"), "bf16 0 -> false");
    static_assert(!parse_prefill_bf16_act_env("false"), "bf16 false -> false");
    static_assert(!parse_prefill_bf16_act_env("2"), "bf16 2 -> false");
    static_assert(parse_prefill_bf16_act_env("1"), "bf16 1 -> true");
    static_assert(parse_prefill_bf16_act_env("TrUe"), "bf16 TrUe -> true");
    static_assert(parse_prefill_bf16_act_env("ON"), "bf16 ON -> true");
    static_assert(parse_prefill_bf16_act_env("yes"), "bf16 yes -> true");

    // Atomic STRATA_CUDA_AUTOTUNE=0 rollback pure resolver checks
    static_assert(resolve_prefill_bf16_act_env("1", true), "bf16 env=1, autotune=1 -> true");
    static_assert(resolve_prefill_bf16_act_env("yes", true), "bf16 env=yes, autotune=1 -> true");
    static_assert(!resolve_prefill_bf16_act_env("1", false), "bf16 env=1, autotune=0 -> false");
    static_assert(!resolve_prefill_bf16_act_env("yes", false), "bf16 env=yes, autotune=0 -> false");
    static_assert(!resolve_prefill_bf16_act_env(nullptr, true), "bf16 env=null, autotune=1 -> false");
    static_assert(!resolve_prefill_bf16_act_env("0", true), "bf16 env=0, autotune=1 -> false");

    // GR-norm rollback & n=32..127 non-spill pure helper checks
    static_assert(prefill_bf16_act_implies_gr_norm(true, false), "bf16=1, gr_explicit_off=0 -> implies GR-norm");
    static_assert(!prefill_bf16_act_implies_gr_norm(true, true), "bf16=1, gr_explicit_off=1 -> explicit rollback wins");
    static_assert(!prefill_bf16_act_implies_gr_norm(false, false), "bf16=0 -> does not imply GR-norm");
    static_assert(!effective_gr_norm_q8_opt_in(false, true, false, 32), "default-OFF tier n=32 unaffected by bf16=1");
    static_assert(!effective_gr_norm_q8_opt_in(false, true, false, 127), "default-OFF tier n=127 unaffected by bf16=1");
    static_assert(effective_gr_norm_q8_opt_in(false, true, false, 128), "default-OFF tier n=128 enabled by bf16=1");
    static_assert(!effective_gr_norm_q8_opt_in(false, true, true, 128), "explicit GR_NORM=0 blocks n=128 even with bf16=1");
    static_assert(effective_gr_norm_q8_opt_in(true, false, false, 32), "explicit GR_NORM=1 keeps n=32 enabled");

    // Pure eligibility predicate should_use_prefill_bf16_act
    static_assert(should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false, false,
                                              false, 128, 4, 2048, 256, 8192),
                  "valid Qwen4 prefill must be eligible");
    static_assert(!should_use_prefill_bf16_act(false, true, false, false, false, false, false, false, false, false,
                                               false, false, 128, 4, 2048, 256, 8192),
                  "bf16_act_env=false must reject");
    static_assert(!should_use_prefill_bf16_act(true, false, false, false, false, false, false, false, false, false,
                                               false, false, 128, 4, 2048, 256, 8192),
                  "fuse_q8p_env=false must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, true, false, false, false, false, false, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "recording=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, true, false, false, false, false, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "dump=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, true, false, false, false, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "split=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, true, false, false, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "loop_on=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, true, false, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "has_cvec=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, true, false, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "rows_of=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, true, false, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "halves=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, true, false,
                                               false, 128, 4, 2048, 256, 8192),
                  "in_co_read=true must reject");
    static_assert(should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false, true,
                                              false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true without in_co_read must be eligible");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, true, true,
                                               false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true with in_co_read=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, true, false, false, false, false, false, false, true,
                                               false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true with dump=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, true, false, false, false, false, false, false, false, true,
                                               false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true with recording=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, true, false, false, false, false, false, true,
                                               false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true with split=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, true, false, false, false, true,
                                               false, 128, 4, 2048, 256, 8192),
                  "layer_major_read=true with has_cvec=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, true, 128, 4, 2048, 256, 8192),
                  "hc_fp8_active=true must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, false, 127, 4, 2048, 256, 8192),
                  "n < 128 must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, false, 128, 2, 2048, 256, 8192),
                  "hc != 4 must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, false, 128, 4, 1024, 256, 8192),
                  "n_embd != 2048 must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, false, 128, 4, 2048, 128, 8192),
                  "hc_lr != 256 must reject");
    static_assert(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false,
                                               false, false, 128, 4, 2048, 256, 4096),
                  "hc_dim != 8192 must reject");

    const char* bf16_env_v = std::getenv("STRATA_POLY_CUDA_PREFILL_BF16_ACT");
    if (!bf16_env_v || !bf16_env_v[0]) {
        if (prefill_bf16_act_enabled()) fail("STRATA_POLY_CUDA_PREFILL_BF16_ACT must default OFF");
    }
    prefill_q8_fuse_override(0);
    prefill_bf16_act_override(1);
    if (prefill_bf16_act_enabled()) fail("prefill_bf16_act_enabled() must require prefill_q8_fuse_enabled()");
    prefill_q8_fuse_override(1);
    if (!prefill_bf16_act_enabled()) fail("prefill_bf16_act_override(1) did not enable when fuse_q8p=1");
    prefill_bf16_act_override(0);
    if (prefill_bf16_act_enabled()) fail("prefill_bf16_act_override(0) did not disable");

    // Live STRATA_CUDA_AUTOTUNE=0 atomic rollback on cached STRATA_POLY_CUDA_PREFILL_BF16_ACT=1
    {
        const char* const kBf16ActVar = "STRATA_POLY_CUDA_PREFILL_BF16_ACT";
        const bool had_prev = (bf16_env_v != nullptr);
        const std::string prev_val = had_prev ? std::string(bf16_env_v) : std::string();
        auto set_var = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        prefill_bf16_act_override(-1);
        cuda_detail::set_cuda_autotune_override_for_test(1);
        set_var(kBf16ActVar, "1");
        prefill_bf16_act_reset_env_cache_for_test();
        if (!prefill_bf16_act_enabled()) fail("STRATA_POLY_CUDA_PREFILL_BF16_ACT=1 did not enable when autotune=1");
        cuda_detail::set_cuda_autotune_override_for_test(0);
        if (prefill_bf16_act_enabled()) fail("STRATA_CUDA_AUTOTUNE=0 must roll back STRATA_POLY_CUDA_PREFILL_BF16_ACT=1 atomically");
        cuda_detail::set_cuda_autotune_override_for_test(1);
        if (!prefill_bf16_act_enabled()) fail("restoring autotune=1 did not restore cached STRATA_POLY_CUDA_PREFILL_BF16_ACT=1");
        if (had_prev) set_var(kBf16ActVar, prev_val.c_str());
        else set_var(kBf16ActVar, nullptr);
        prefill_bf16_act_reset_env_cache_for_test();
        cuda_detail::set_cuda_autotune_override_for_test(-1);
    }

    prefill_bf16_act_override(-1);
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

#if defined(STRATA_POLY_HAS_KV_COW)
    // 2-segment KV CoW direct q8p_act parity (both Q8_0 and NVFP4, single-chunk 128 + multi-chunk {64, 66, 1} tail
    // fallback, across boundary-crossing pfx_len={1, 15, 16, 17, 64, 464}): 0-ULP bit-exact vs single-seg concatenated!
    // Use an isolated RNG so adding CoW coverage does not perturb downstream test RNG streams.
    std::mt19937 cow_rng(20260417u);
    for (bool use_nvfp4 : {false, true}) {
        for (int pfx_len : {1, 15, 16, 17, 64, 464}) {
            const int sfx_len = kv_rows - pfx_len;
            int8_t* d_pkq8_c = nullptr;
            uint16_t* d_pkq8_s = nullptr;
            int8_t* d_pvq8_c = nullptr;
            uint16_t* d_pvq8_s = nullptr;
            int8_t* d_skq8_c = nullptr;
            uint16_t* d_skq8_s = nullptr;
            int8_t* d_svq8_c = nullptr;
            uint16_t* d_svq8_s = nullptr;
            uint8_t* d_pknv4 = nullptr;
            uint8_t* d_pvnv4 = nullptr;
            uint8_t* d_sknv4 = nullptr;
            uint8_t* d_svnv4 = nullptr;

            QsaKv2Seg pfx{};
            pfx.pfx_len = pfx_len;
            Kvq8 sfx_kq8{}, sfx_vq8{};
            if (use_nvfp4) {
                d_pknv4 = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * nv4_row_b);
                d_pvnv4 = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * nv4_row_b);
                d_sknv4 = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * nv4_row_b);
                d_svnv4 = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * nv4_row_b);
                ck(cudaMemcpyAsync(d_pknv4, d_knv4, static_cast<size_t>(pfx_len) * nv4_row_b, cudaMemcpyDeviceToDevice, st), "pk4");
                ck(cudaMemcpyAsync(d_pvnv4, d_vnv4, static_cast<size_t>(pfx_len) * nv4_row_b, cudaMemcpyDeviceToDevice, st), "pv4");
                ck(cudaMemcpyAsync(d_sknv4, d_knv4 + static_cast<size_t>(pfx_len) * nv4_row_b,
                                   static_cast<size_t>(sfx_len) * nv4_row_b, cudaMemcpyDeviceToDevice, st), "sk4");
                ck(cudaMemcpyAsync(d_svnv4, d_vnv4 + static_cast<size_t>(pfx_len) * nv4_row_b,
                                   static_cast<size_t>(sfx_len) * nv4_row_b, cudaMemcpyDeviceToDevice, st), "sv4");
                pfx.k_nvfp4 = d_pknv4;
                pfx.v_nvfp4 = d_pvnv4;
            } else {
                const size_t ss_q8 = rs_q8 >> 5;
                d_pkq8_c = d_alloc<int8_t>(static_cast<size_t>(pfx_len) * rs_q8);
                d_pkq8_s = d_alloc<uint16_t>(static_cast<size_t>(pfx_len) * ss_q8);
                d_pvq8_c = d_alloc<int8_t>(static_cast<size_t>(pfx_len) * rs_q8);
                d_pvq8_s = d_alloc<uint16_t>(static_cast<size_t>(pfx_len) * ss_q8);
                d_skq8_c = d_alloc<int8_t>(static_cast<size_t>(sfx_len) * rs_q8);
                d_skq8_s = d_alloc<uint16_t>(static_cast<size_t>(sfx_len) * ss_q8);
                d_svq8_c = d_alloc<int8_t>(static_cast<size_t>(sfx_len) * rs_q8);
                d_svq8_s = d_alloc<uint16_t>(static_cast<size_t>(sfx_len) * ss_q8);
                ck(cudaMemcpyAsync(d_pkq8_c, d_kq8_c, static_cast<size_t>(pfx_len) * rs_q8, cudaMemcpyDeviceToDevice, st), "pkc");
                ck(cudaMemcpyAsync(d_pkq8_s, d_kq8_s, static_cast<size_t>(pfx_len) * ss_q8 * 2, cudaMemcpyDeviceToDevice, st), "pks");
                ck(cudaMemcpyAsync(d_pvq8_c, d_vq8_c, static_cast<size_t>(pfx_len) * rs_q8, cudaMemcpyDeviceToDevice, st), "pvc");
                ck(cudaMemcpyAsync(d_pvq8_s, d_vq8_s, static_cast<size_t>(pfx_len) * ss_q8 * 2, cudaMemcpyDeviceToDevice, st), "pvs");
                ck(cudaMemcpyAsync(d_skq8_c, d_kq8_c + static_cast<size_t>(pfx_len) * rs_q8,
                                   static_cast<size_t>(sfx_len) * rs_q8, cudaMemcpyDeviceToDevice, st), "skc");
                ck(cudaMemcpyAsync(d_skq8_s, d_kq8_s + static_cast<size_t>(pfx_len) * ss_q8,
                                   static_cast<size_t>(sfx_len) * ss_q8 * 2, cudaMemcpyDeviceToDevice, st), "sks");
                ck(cudaMemcpyAsync(d_svq8_c, d_vq8_c + static_cast<size_t>(pfx_len) * rs_q8,
                                   static_cast<size_t>(sfx_len) * rs_q8, cudaMemcpyDeviceToDevice, st), "svc");
                ck(cudaMemcpyAsync(d_svq8_s, d_vq8_s + static_cast<size_t>(pfx_len) * ss_q8,
                                   static_cast<size_t>(sfx_len) * ss_q8 * 2, cudaMemcpyDeviceToDevice, st), "svs");
                pfx.k = {d_pkq8_c, d_pkq8_s};
                pfx.v = {d_pvq8_c, d_pvq8_s};
                sfx_kq8 = {d_skq8_c, d_skq8_s, rs_q8};
                sfx_vq8 = {d_svq8_c, d_svq8_s, rs_q8};
            }

            const std::vector<std::vector<int>> cow_plans =
                (pfx_len == 464) ? std::vector<std::vector<int>>{{128}, {64, 66, 1}}
                                 : std::vector<std::vector<int>>{{33}};
            for (const auto& plan : cow_plans) {
                const int total_rows = std::accumulate(plan.begin(), plan.end(), 0);
                const auto h_q = make_randn(static_cast<size_t>(total_rows) * hq, cow_rng, 0.8f);
                const auto h_qg = make_randn(static_cast<size_t>(total_rows) * (2 * hq), cow_rng, 1.0f);

                std::vector<int32_t> h_sel_ids(static_cast<size_t>(total_rows) * sel_cap, 0);
                std::vector<int32_t> h_sel_cnt(static_cast<size_t>(total_rows), 0);
                for (int r = 0; r < total_rows; ++r) {
                    std::vector<int32_t> s;
                    const int lo = std::max(0, pfx_len - 4 - (r % 5));
                    const int hi = std::min(kv_rows, pfx_len + 5 + ((r * 3) % 7));
                    for (int c = lo; c < hi; ++c) s.push_back(c);
                    const int stride = (r & 1) ? 5 : 3;
                    for (int c = (r % stride); c < kv_rows && (int) s.size() < sel_cap; c += stride) {
                        if (c < lo || c >= hi) s.push_back(c);
                    }
                    std::sort(s.begin(), s.end());
                    s.erase(std::unique(s.begin(), s.end()), s.end());
                    if ((int) s.size() > sel_cap) s.resize(sel_cap);
                    h_sel_cnt[r] = static_cast<int32_t>(s.size());
                    std::memcpy(&h_sel_ids[static_cast<size_t>(r) * sel_cap], s.data(), s.size() * sizeof(int32_t));
                }

                float* d_q = d_upload(h_q);
                float* d_qg = d_upload(h_qg);
                int32_t* d_sel_ids = d_upload(h_sel_ids);
                int32_t* d_sel_cnt = d_upload(h_sel_cnt);
                float* d_att_tmp = d_alloc<float>(static_cast<size_t>(total_rows) * hq);
                float* d_part = d_alloc<float>(static_cast<size_t>(total_rows) * 1024u);
                const size_t act_b = prefill_q8::act_bytes(total_rows, hq);
                uint8_t* d_act_1s = d_alloc<uint8_t>(act_b);
                uint8_t* d_act_2s = d_alloc<uint8_t>(act_b);
                ck(cudaMemsetAsync(d_act_1s, 0xA5, act_b, st), "poison cow 1s");
                ck(cudaMemsetAsync(d_act_2s, 0xA5, act_b, st), "poison cow 2s");

                // Single-segment concatenated q8p_act reference (and m==1 fallback via non-v3 attend + mul_sigmoid
                // matching Qwen4::attn's CoW m==1 fallback so ALL rows including m==1 are 0-ULP comparable!).
                int off = 0;
                for (int m : plan) {
                    const bool ok_1s = use_nvfp4
                        ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                           d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, nullptr, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows,
                                           nullptr, /*sel_sorted=*/true, d_act_1s, total_rows, off)
                        : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                           nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, nullptr, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows,
                                           nullptr, /*sel_sorted=*/true, d_act_1s, total_rows, off);
                    if (m >= 2 && !ok_1s) fail("CoW q8p single-seg ref failed on m >= 2");
                    if (!ok_1s) {
                        float* out_sub = d_att_tmp + static_cast<size_t>(off) * hq;
                        // Match the 2-seg m<=16 fallback (which bypasses v3 split-K) so row 130 is also 0-ULP exact.
                        q4_qsa_v3_override(0);
                        if (use_nvfp4) {
                            q4_qsa_attend_nvfp4(d_q + static_cast<size_t>(off) * hq, d_knv4, d_vnv4,
                                                d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                                d_sel_cnt + off, out_sub, d_part,
                                                static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale,
                                                0, st, nullptr);
                        } else {
                            q4_qsa_attend(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                          d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap, d_sel_cnt + off,
                                          out_sub, d_part, static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv,
                                          m, scale, 0, st, nullptr);
                        }
                        q4_qsa_v3_override(1);
                        mul_sigmoid(out_sub, d_qg + static_cast<size_t>(off) * (2 * hq) + dim, dim, m * n_head,
                                    2 * dim, false, st);
                        prefill_q8::quantize_f32_slice(out_sub, m, off, total_rows, hq, hq, d_act_1s, st);
                    }
                    off += m;
                }
                prefill_q8::zero_act_scale_tail(d_act_1s, total_rows, hq, st);

                // 2-segment CoW direct q8p_act path (exact Qwen4::attn sequence).
                off = 0;
                for (int m : plan) {
                    const bool ok_2s = use_nvfp4
                        ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                           d_sknv4, d_svnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, nullptr, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows,
                                           &pfx, /*sel_sorted=*/true, d_act_2s, total_rows, off)
                        : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, sfx_kq8, sfx_vq8,
                                           nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                           d_sel_cnt + off, nullptr, d_part,
                                           static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                           d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows,
                                           &pfx, /*sel_sorted=*/true, d_act_2s, total_rows, off);
                    if (m >= 2 && !ok_2s) fail("CoW q8p 2-seg failed on m >= 2");
                    if (m < 2 && ok_2s) fail("CoW q8p 2-seg must fail closed on m < 2");
                    if (!ok_2s) {
                        float* out_sub = d_att_tmp + static_cast<size_t>(off) * hq;
                        const bool ok_v3_fb = use_nvfp4
                            ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                               d_sknv4, d_svnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap,
                                               sel_cap, d_sel_cnt + off, out_sub, d_part,
                                               static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0,
                                               st, d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows, &pfx)
                            : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, sfx_kq8, sfx_vq8,
                                               nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap,
                                               sel_cap, d_sel_cnt + off, out_sub, d_part,
                                               static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0,
                                               st, d_qg + static_cast<size_t>(off) * (2 * hq), nullptr, kv_rows, &pfx);
                        if (!ok_v3_fb) {
                            if (use_nvfp4) {
                                q4_qsa_attend_nvfp4(d_q + static_cast<size_t>(off) * hq, d_sknv4, d_svnv4,
                                                    d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                                    d_sel_cnt + off, out_sub, d_part,
                                                    static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m,
                                                    scale, 0, st, &pfx);
                            } else {
                                q4_qsa_attend(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, sfx_kq8, sfx_vq8,
                                              d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap, d_sel_cnt + off,
                                              out_sub, d_part, static_cast<size_t>(total_rows) * 1024u, dim, n_head,
                                              n_kv, m, scale, 0, st, &pfx);
                            }
                            mul_sigmoid(out_sub, d_qg + static_cast<size_t>(off) * (2 * hq) + dim, dim, m * n_head,
                                        2 * dim, false, st);
                        }
                        prefill_q8::quantize_f32_slice(out_sub, m, off, total_rows, hq, hq, d_act_2s, st);
                    }
                    off += m;
                }
                prefill_q8::zero_act_scale_tail(d_act_2s, total_rows, hq, st);
                ck(cudaStreamSynchronize(st), "sync cow qsa q8p");

                char tag[128];
                std::snprintf(tag, sizeof(tag), "qsa_pair_q8p_cow fmt=%s pfx=%d rows=%d",
                              use_nvfp4 ? "nvfp4" : "q8", pfx_len, total_rows);
                verify_q8_act_bit_exact(d_download(d_act_2s, act_b), d_download(d_act_1s, act_b), total_rows, hq, tag);

                cudaFree(d_q);
                cudaFree(d_qg);
                cudaFree(d_sel_ids);
                cudaFree(d_sel_cnt);
                cudaFree(d_att_tmp);
                cudaFree(d_part);
                cudaFree(d_act_1s);
                cudaFree(d_act_2s);
            }
            if (d_pkq8_c) cudaFree(d_pkq8_c);
            if (d_pkq8_s) cudaFree(d_pkq8_s);
            if (d_pvq8_c) cudaFree(d_pvq8_c);
            if (d_pvq8_s) cudaFree(d_pvq8_s);
            if (d_skq8_c) cudaFree(d_skq8_c);
            if (d_skq8_s) cudaFree(d_skq8_s);
            if (d_svq8_c) cudaFree(d_svq8_c);
            if (d_svq8_s) cudaFree(d_svq8_s);
            if (d_pknv4) cudaFree(d_pknv4);
            if (d_pvnv4) cudaFree(d_pvnv4);
            if (d_sknv4) cudaFree(d_sknv4);
            if (d_svnv4) cudaFree(d_svnv4);
        }
    }
#endif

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
    std::printf("[PASS] test_qsa_pair_q8p (0-ULP bitwise Q8 & NVFP4, 1-seg & 2-seg CoW, multi-chunk + odd tail fallback, fail-closed)\n");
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

// ============================================================================
// Test 9: BF16 prefill GR residual kernels + q4_bf16_to_f32_inplace
//   - q4_gr_norm_rs_q8_planes_bf16 (INIT_FROM_F32_R, WRITE_PREV+FP32 bo, WRITE_PREV+BF16 bo)
//   - q4_gr_up_mean_tc_q8p_bf16 (MIXED_MODE = 0, 1, 2 + fail-closed)
//   - q4_gr_write_bf16_to_f32 (0-ULP vs bf16->f32 + q4_gr_write)
//   - q4_bf16_to_f32_inplace (scratch != nullptr & scratch == nullptr)
// ============================================================================
void verify_u16_bit_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* tag) {
    if (got.size() != ref.size()) fail("verify_u16_bit_exact: size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            std::fprintf(stderr, "FAIL %s: u16 mismatch at idx %zu: got=0x%04x ref=0x%04x\n",
                         tag, i, static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
            std::exit(1);
        }
    }
}

void verify_f32_ulp(const std::vector<float>& got, const std::vector<float>& ref,
                    uint32_t max_ulp, const char* tag) {
    if (got.size() != ref.size()) fail("verify_f32_ulp: size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite at idx %zu: got=%g ref=%g\n", tag, i, got[i], ref[i]);
            std::exit(1);
        }
        uint32_t gb = 0, rb = 0;
        std::memcpy(&gb, &got[i], 4);
        std::memcpy(&rb, &ref[i], 4);
        const uint32_t ulp = (gb >= rb) ? (gb - rb) : (rb - gb);
        if (ulp > max_ulp) {
            std::fprintf(stderr, "FAIL %s: ULP mismatch at idx %zu: got=%.8g (0x%08x) ref=%.8g (0x%08x) ulp=%u\n",
                         tag, i, got[i], gb, ref[i], rb, ulp);
            std::exit(1);
        }
    }
}

void verify_q8_act_near_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
                              int64_t rows, int64_t cols, const char* tag) {
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t sc_off = (code_bytes + 15u) & ~size_t(15u);
    const int64_t nb = cols >> 5;
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const float* gs = reinterpret_cast<const float*>(got.data() + sc_off);
    const float* rs = reinterpret_cast<const float*>(ref.data() + sc_off);
    // Tail rows [rows, sc_ld) must be exact 0.0f bits.
    for (int64_t kb = 0; kb < nb; ++kb) {
        for (int64_t r = rows; r < sc_ld; ++r) {
            uint32_t gb = 0;
            std::memcpy(&gb, gs + static_cast<size_t>(kb * sc_ld + r), 4);
            if (gb != 0u) {
                std::fprintf(stderr, "FAIL %s: non-zero scale tail kb=%lld r=%lld (0x%08x)\n",
                             tag, (long long) kb, (long long) r, gb);
                std::exit(1);
            }
        }
    }
    double err_sq = 0.0, ref_sq = 0.0;
    int max_code_diff = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t kb = 0; kb < nb; ++kb) {
            const float g_sc = gs[static_cast<size_t>(kb * sc_ld + r)];
            const float r_sc = rs[static_cast<size_t>(kb * sc_ld + r)];
            for (int i = 0; i < 32; ++i) {
                const size_t idx = static_cast<size_t>(r * cols + kb * 32 + i);
                const int gc = static_cast<int>(static_cast<int8_t>(got[idx]));
                const int rc = static_cast<int>(static_cast<int8_t>(ref[idx]));
                max_code_diff = std::max(max_code_diff, std::abs(gc - rc));
                const double gv = static_cast<double>(gc) * static_cast<double>(g_sc);
                const double rv = static_cast<double>(rc) * static_cast<double>(r_sc);
                const double d = gv - rv;
                err_sq += d * d;
                ref_sq += rv * rv;
            }
        }
    }
    const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    if (max_code_diff > 1 || rel_l2 > 1e-5) {
        std::fprintf(stderr, "FAIL %s: q8_act mismatch max_code_diff=%d rel_l2=%.3e\n",
                     tag, max_code_diff, rel_l2);
        std::exit(1);
    }
}

void test_gr_bf16_kernels(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_dim = n_embd * hc;
    constexpr int k = 256;
    constexpr float eps = 1e-6f;

    const auto h_wnorm = make_randn(static_cast<size_t>(hc_dim), rng, 0.9f);
    const auto h_wup_f = make_randn(static_cast<size_t>(hc_dim) * k, rng, 0.25f);
    std::vector<uint16_t> h_wup(h_wup_f.size());
    for (size_t i = 0; i < h_wup_f.size(); ++i) h_wup[i] = f32_to_bf16_rne(h_wup_f[i]);
    float* d_wnorm = d_upload(h_wnorm);
    uint16_t* d_wup = d_upload(h_wup);

    // 9a: q4_gr_norm_rs_q8_planes_bf16 (all 3 template modes)
    for (int rows : {1, 17, 129, 256}) {
        const size_t r_elems = static_cast<size_t>(rows) * hc_dim;
        const size_t bo_elems = static_cast<size_t>(rows) * n_embd;
        const size_t rs_elems = static_cast<size_t>(rows) * hc;
        const size_t act_b = prefill_q8::act_bytes(rows, hc_dim);

        const auto h_r_f32 = make_randn(r_elems, rng, 0.9f);
        std::vector<uint16_t> h_r_bf16(r_elems);
        std::vector<float> h_r_from_bf16(r_elems);
        for (size_t i = 0; i < r_elems; ++i) {
            h_r_bf16[i] = f32_to_bf16_rne(h_r_f32[i]);
            h_r_from_bf16[i] = bf16_to_f32_bits(h_r_bf16[i]);
        }
        const auto h_bo_f32 = make_randn(bo_elems, rng, 0.7f);
        std::vector<uint16_t> h_bo_bf16(bo_elems);
        std::vector<float> h_bo_from_bf16(bo_elems);
        for (size_t i = 0; i < bo_elems; ++i) {
            h_bo_bf16[i] = f32_to_bf16_rne(h_bo_f32[i]);
            h_bo_from_bf16[i] = bf16_to_f32_bits(h_bo_bf16[i]);
        }
        const auto h_inj = make_randn(rs_elems, rng, 1.2f);

        float* d_r_init = d_upload(h_r_f32);
        float* d_r_ref = d_alloc<float>(r_elems);
        uint16_t* d_r_bf16 = d_alloc<uint16_t>(r_elems);
        float* d_bo_f32 = d_upload(h_bo_f32);
        float* d_bo_from_bf16 = d_upload(h_bo_from_bf16);
        uint16_t* d_bo_bf16 = d_upload(h_bo_bf16);
        float* d_inj = d_upload(h_inj);
        float* d_rs_ref = d_alloc<float>(rs_elems);
        float* d_rs_got = d_alloc<float>(rs_elems);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

        // Mode A: INIT_FROM_F32_R = true, WRITE_PREV = false
        ck(cudaMemcpyAsync(d_r_ref, d_r_init, r_elems * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy r_ref A");
        ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref A");
        ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison act_got A");
        q4_gr_norm_rs_q8_planes(d_r_ref, nullptr, nullptr, d_wnorm, d_rs_ref, nullptr, d_act_ref,
                                n_embd, hc, rows, eps, st);
        q4_gr_norm_rs_q8_planes_bf16(d_r_bf16, d_r_init, nullptr, false, nullptr, d_wnorm, d_rs_got, d_act_got,
                                     n_embd, hc, rows, eps, st);
        ck(cudaStreamSynchronize(st), "sync norm_bf16 A");
        char tag[128];
        std::snprintf(tag, sizeof(tag), "gr_norm_bf16 INIT_F32 rows=%d", rows);
        verify_u16_bit_exact(d_download(d_r_bf16, r_elems), h_r_bf16, tag);
        verify_f32_ulp(d_download(d_rs_got, rs_elems), d_download(d_rs_ref, rs_elems), 4u, tag);
        verify_q8_act_near_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, hc_dim, tag);

        // Mode B: WRITE_PREV = true, BO_BF16 = false (FP32 block_out)
        ck(cudaMemcpyAsync(d_r_ref, h_r_from_bf16.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D B");
        ck(cudaMemcpyAsync(d_r_bf16, h_r_bf16.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D B16");
        ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref B");
        ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison act_got B");
        q4_gr_norm_rs_q8_planes(d_r_ref, d_bo_f32, d_inj, d_wnorm, d_rs_ref, nullptr, d_act_ref,
                                n_embd, hc, rows, eps, st);
        q4_gr_norm_rs_q8_planes_bf16(d_r_bf16, nullptr, d_bo_f32, false, d_inj, d_wnorm, d_rs_got, d_act_got,
                                     n_embd, hc, rows, eps, st);
        ck(cudaStreamSynchronize(st), "sync norm_bf16 B");
        const auto h_r_ref_b = d_download(d_r_ref, r_elems);
        std::vector<uint16_t> h_r_ref_b16(r_elems);
        for (size_t i = 0; i < r_elems; ++i) h_r_ref_b16[i] = f32_to_bf16_rne(h_r_ref_b[i]);
        std::snprintf(tag, sizeof(tag), "gr_norm_bf16 WRITE_FP32_BO rows=%d", rows);
        verify_u16_bit_exact(d_download(d_r_bf16, r_elems), h_r_ref_b16, tag);
        verify_f32_ulp(d_download(d_rs_got, rs_elems), d_download(d_rs_ref, rs_elems), 4u, tag);
        verify_q8_act_near_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, hc_dim, tag);

        // Mode C: WRITE_PREV = true, BO_BF16 = true (BF16 block_out)
        ck(cudaMemcpyAsync(d_r_ref, h_r_from_bf16.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D C");
        ck(cudaMemcpyAsync(d_r_bf16, h_r_bf16.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D C16");
        ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref C");
        ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison act_got C");
        q4_gr_norm_rs_q8_planes(d_r_ref, d_bo_from_bf16, d_inj, d_wnorm, d_rs_ref, nullptr, d_act_ref,
                                n_embd, hc, rows, eps, st);
        q4_gr_norm_rs_q8_planes_bf16(d_r_bf16, nullptr, d_bo_bf16, true, d_inj, d_wnorm, d_rs_got, d_act_got,
                                     n_embd, hc, rows, eps, st);
        ck(cudaStreamSynchronize(st), "sync norm_bf16 C");
        const auto h_r_ref_c = d_download(d_r_ref, r_elems);
        std::vector<uint16_t> h_r_ref_c16(r_elems);
        for (size_t i = 0; i < r_elems; ++i) h_r_ref_c16[i] = f32_to_bf16_rne(h_r_ref_c[i]);
        std::snprintf(tag, sizeof(tag), "gr_norm_bf16 WRITE_BF16_BO rows=%d", rows);
        verify_u16_bit_exact(d_download(d_r_bf16, r_elems), h_r_ref_c16, tag);
        verify_f32_ulp(d_download(d_rs_got, rs_elems), d_download(d_rs_ref, rs_elems), 4u, tag);
        verify_q8_act_near_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, hc_dim, tag);

        // 9c: q4_gr_write_bf16_to_f32 vs bf16->f32 + q4_gr_write
        float* d_r_wr_got = d_alloc<float>(r_elems);
        ck(cudaMemcpyAsync(d_r_ref, h_r_from_bf16.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D wr");
        ck(cudaMemcpyAsync(d_r_bf16, h_r_bf16.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D wr16");
        q4_gr_write(d_r_ref, d_bo_f32, d_inj, n_embd, hc, rows, st);
        q4_gr_write_bf16_to_f32(d_r_bf16, d_bo_f32, d_inj, d_r_wr_got, n_embd, hc, rows, st);
        ck(cudaStreamSynchronize(st), "sync gr_write_bf16_to_f32");
        std::snprintf(tag, sizeof(tag), "gr_write_bf16_to_f32 rows=%d", rows);
        verify_f32_bit_exact(d_download(d_r_wr_got, r_elems), d_download(d_r_ref, r_elems), tag);

        cudaFree(d_r_wr_got);
        cudaFree(d_r_init);
        cudaFree(d_r_ref);
        cudaFree(d_r_bf16);
        cudaFree(d_bo_f32);
        cudaFree(d_bo_from_bf16);
        cudaFree(d_bo_bf16);
        cudaFree(d_inj);
        cudaFree(d_rs_ref);
        cudaFree(d_rs_got);
        cudaFree(d_act_ref);
        cudaFree(d_act_got);
    }

    // 9b: q4_gr_up_mean_tc_q8p_bf16 (MIXED_MODE = 0, 1, 2) across rows = 1..512
    for (int rows : {1, 17, 129, 256, 512}) {
        const auto h_lo_f = make_randn(static_cast<size_t>(rows) * k, rng, 0.4f);
        std::vector<uint16_t> h_lo(h_lo_f.size());
        for (size_t i = 0; i < h_lo_f.size(); ++i) h_lo[i] = f32_to_bf16_rne(h_lo_f[i]);
        auto h_r_raw = make_randn(static_cast<size_t>(rows) * hc_dim, rng, 0.8f);
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < 32; ++d) h_r_raw[static_cast<size_t>(c) * n_embd + 64 + d] = 0.0f;
        }
        std::vector<uint16_t> h_r_bf16(h_r_raw.size());
        std::vector<float> h_r_f32(h_r_raw.size());
        for (size_t i = 0; i < h_r_raw.size(); ++i) {
            h_r_bf16[i] = f32_to_bf16_rne(h_r_raw[i]);
            h_r_f32[i] = bf16_to_f32_bits(h_r_bf16[i]);
        }
        auto h_rs = make_randn(static_cast<size_t>(rows) * hc, rng, 0.3f);
        for (float& x : h_rs) x = std::fabs(x) + 0.1f;

        uint16_t* d_lo = d_upload(h_lo);
        uint16_t* d_r_bf16 = d_upload(h_r_bf16);
        float* d_r_f32 = d_upload(h_r_f32);
        float* d_rs = d_upload(h_rs);

        const size_t mix_elems = static_cast<size_t>(rows) * n_embd;
        const size_t act_b = prefill_q8::act_bytes(rows, n_embd);
        float* d_mix_ref = d_alloc<float>(mix_elems);
        float* d_mix_f32 = d_alloc<float>(mix_elems + 4u);
        uint16_t* d_mix_bf16 = d_alloc<uint16_t>(mix_elems + 4u);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_m0 = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_m1 = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_m2 = d_alloc<uint8_t>(act_b);

        ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison up_bf16 ref");
        ck(cudaMemsetAsync(d_act_m0, 0x5A, act_b, st), "poison up_bf16 m0");
        ck(cudaMemsetAsync(d_act_m1, 0x5A, act_b, st), "poison up_bf16 m1");
        ck(cudaMemsetAsync(d_act_m2, 0x5A, act_b, st), "poison up_bf16 m2");

        if (!q4_gr_up_mean_tc_q8p(d_lo, d_wup, d_r_f32, d_rs, d_wnorm, d_mix_ref, d_act_ref,
                                 rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p ref failed");
        }
        if (!q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, nullptr, 0, d_act_m0,
                                      rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16(mode=0) failed");
        }
        if (!q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, d_mix_f32, 1, d_act_m1,
                                      rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16(mode=1) failed");
        }
        if (!q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, d_mix_bf16, 2, d_act_m2,
                                      rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16(mode=2) failed");
        }
        ck(cudaStreamSynchronize(st), "sync gr_up_mean_tc_q8p_bf16");

        const auto h_mix_ref = d_download(d_mix_ref, mix_elems);
        std::vector<uint16_t> h_mix_ref_bf16(mix_elems);
        for (size_t i = 0; i < mix_elems; ++i) h_mix_ref_bf16[i] = f32_to_bf16_rne(h_mix_ref[i]);
        const auto h_act_ref = d_download(d_act_ref, act_b);

        char tag[128];
        std::snprintf(tag, sizeof(tag), "gr_up_bf16 mode0 rows=%d", rows);
        verify_q8_act_bit_exact(d_download(d_act_m0, act_b), h_act_ref, rows, n_embd, tag);
        std::snprintf(tag, sizeof(tag), "gr_up_bf16 mode1 rows=%d", rows);
        verify_q8_act_bit_exact(d_download(d_act_m1, act_b), h_act_ref, rows, n_embd, tag);
        verify_f32_bit_exact(d_download(d_mix_f32, mix_elems), h_mix_ref, tag);
        std::snprintf(tag, sizeof(tag), "gr_up_bf16 mode2 rows=%d", rows);
        verify_q8_act_bit_exact(d_download(d_act_m2, act_b), h_act_ref, rows, n_embd, tag);
        verify_u16_bit_exact(d_download(d_mix_bf16, mix_elems), h_mix_ref_bf16, tag);

        // Fail-closed checks
        if (q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, nullptr, 1, d_act_m1,
                                     rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16 accepted mode=1 with nullptr mixed");
        }
        if (q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, d_mix_bf16, 3, d_act_m2,
                                     rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16 accepted invalid mixed_mode=3");
        }
        if (q4_gr_up_mean_tc_q8p_bf16(d_lo, d_wup, d_r_bf16, d_rs, d_wnorm, d_mix_bf16 + 1, 2, d_act_m2,
                                     rows, n_embd, hc, k, st)) {
            fail("q4_gr_up_mean_tc_q8p_bf16 accepted misaligned BF16 mixed");
        }

        cudaFree(d_lo);
        cudaFree(d_r_bf16);
        cudaFree(d_r_f32);
        cudaFree(d_rs);
        cudaFree(d_mix_ref);
        cudaFree(d_mix_f32);
        cudaFree(d_mix_bf16);
        cudaFree(d_act_ref);
        cudaFree(d_act_m0);
        cudaFree(d_act_m1);
        cudaFree(d_act_m2);
    }

    // 9d: q4_bf16_to_f32_inplace (scratch != nullptr & scratch == nullptr)
    for (size_t n : {size_t(1), size_t(7), size_t(15), size_t(257), size_t(4096), size_t(131073)}) {
        const auto h_raw = make_randn(n, rng, 2.0f);
        std::vector<uint16_t> h_b(n);
        std::vector<float> h_ref(n);
        for (size_t i = 0; i < n; ++i) {
            h_b[i] = f32_to_bf16_rne(h_raw[i]);
            h_ref[i] = bf16_to_f32_bits(h_b[i]);
        }
        float* d_buf = d_alloc<float>(n);
        uint16_t* d_scratch = d_alloc<uint16_t>(n);
        for (bool use_scratch : {true, false}) {
            ck(cudaMemsetAsync(d_buf, 0xCC, n * sizeof(float), st), "poison inplace");
            ck(cudaMemcpyAsync(d_buf, h_b.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice, st), "H2D inplace");
            q4_bf16_to_f32_inplace(d_buf, use_scratch ? static_cast<void*>(d_scratch) : nullptr, n, st);
            ck(cudaStreamSynchronize(st), "sync inplace");
            char tag[96];
            std::snprintf(tag, sizeof(tag), "bf16_to_f32_inplace n=%zu scratch=%d", n, (int) use_scratch);
            verify_f32_bit_exact(d_download(d_buf, n), h_ref, tag);
        }
        cudaFree(d_buf);
        cudaFree(d_scratch);
    }

    cudaFree(d_wnorm);
    cudaFree(d_wup);
    std::printf("[PASS] test_gr_bf16_kernels (0-ULP gr_norm_bf16 x3, gr_up_bf16 mode 0/1/2, gr_write_bf16, inplace)\n");
}

// ============================================================================
// Test 10: DenseTc BF16 prefill activation paths
//   - DenseTc::mul_bf16_with_shgate_bf16 (USE_U4=true & fallback, router 0-ULP, shgate <1e-6)
//   - Per-segment epi_override (mixed StoreBF16 + Store) & mul_q8_prepared(..., out_bf16=true)
// ============================================================================
void test_dense_tc_bf16_prefill(std::mt19937& rng, cudaStream_t st) {
    constexpr int kTypeBF16 = 30;
    void* blas = blas_create(st);
    if (!blas) fail("blas_create returned nullptr");
    DenseTc dtc(false);

    // 10a: mul_bf16_with_shgate_bf16 (aligned n_in%8==0 USE_U4 path + 8B-aligned non-16B USE_U4=false fallback)
    struct RouterCase { int n_in; int n_out; int rows; bool offset_s_8b; };
    const RouterCase rcases[] = {
        {2048, 256, 129, false},
        {2048, 256, 256, false},
        {512,  64,  131, true},
    };
    double worst_rel_l2 = 0.0;
    for (const RouterCase& c : rcases) {
        const auto h_w_f = make_randn(static_cast<size_t>(c.n_out) * c.n_in, rng, 0.3f);
        std::vector<uint16_t> h_w(h_w_f.size());
        for (size_t i = 0; i < h_w_f.size(); ++i) h_w[i] = f32_to_bf16_rne(h_w_f[i]);
        const size_t s_pad = c.offset_s_8b ? 4u : 0u;
        const auto h_s_f = make_randn(static_cast<size_t>(c.n_in), rng, 0.5f);
        std::vector<uint16_t> h_s(s_pad + h_s_f.size(), 0u);
        for (size_t i = 0; i < h_s_f.size(); ++i) h_s[s_pad + i] = f32_to_bf16_rne(h_s_f[i]);
        const auto h_x_raw = make_randn(static_cast<size_t>(c.rows) * c.n_in, rng, 0.9f);
        std::vector<uint16_t> h_x_bf16(h_x_raw.size());
        std::vector<float> h_x_f32(h_x_raw.size());
        for (size_t i = 0; i < h_x_raw.size(); ++i) {
            h_x_bf16[i] = f32_to_bf16_rne(h_x_raw[i]);
            h_x_f32[i] = bf16_to_f32_bits(h_x_bf16[i]);
        }

        std::vector<double> h_sg_ref(static_cast<size_t>(c.rows), 0.0);
        for (int t = 0; t < c.rows; ++t) {
            double acc = 0.0;
            for (int k = 0; k < c.n_in; ++k) {
                acc += static_cast<double>(h_x_f32[static_cast<size_t>(t) * c.n_in + k]) *
                       static_cast<double>(bf16_to_f32_bits(h_s[s_pad + static_cast<size_t>(k)]));
            }
            h_sg_ref[static_cast<size_t>(t)] = acc;
        }

        uint16_t* d_w = d_upload(h_w);
        uint16_t* d_s_base = d_upload(h_s);
        const uint16_t* d_s = d_s_base + s_pad;
        uint16_t* d_x_bf16 = d_upload(h_x_bf16);
        float* d_x_f32 = d_upload(h_x_f32);
        float* d_y_ref = d_alloc<float>(static_cast<size_t>(c.rows) * c.n_out);
        float* d_y_got = d_alloc<float>(static_cast<size_t>(c.rows) * c.n_out);
        float* d_sg_got = d_alloc<float>(static_cast<size_t>(c.rows));

        if (!dtc.mul(blas, kTypeBF16, d_w, c.n_in, c.n_out, d_x_f32, d_y_ref, c.rows, st)) {
            fail("mul(BF16) ref failed in 10a");
        }
        if (!dtc.mul_bf16_with_shgate_bf16(blas, d_w, c.n_in, c.n_out, d_s, d_x_bf16,
                                           d_y_got, d_sg_got, c.rows, st)) {
            fail("mul_bf16_with_shgate_bf16 failed");
        }
        ck(cudaStreamSynchronize(st), "sync mul_bf16_with_shgate_bf16");
        char tag[128];
        std::snprintf(tag, sizeof(tag), "mul_bf16_with_shgate_bf16 router (%dx%d n=%d)", c.n_in, c.n_out, c.rows);
        verify_f32_bit_exact(d_download(d_y_got, static_cast<size_t>(c.rows) * c.n_out),
                             d_download(d_y_ref, static_cast<size_t>(c.rows) * c.n_out), tag);

        const auto h_sg = d_download(d_sg_got, static_cast<size_t>(c.rows));
        double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
        for (int t = 0; t < c.rows; ++t) {
            const double diff = static_cast<double>(h_sg[static_cast<size_t>(t)]) - h_sg_ref[static_cast<size_t>(t)];
            max_abs = std::max(max_abs, std::fabs(diff));
            err_sq += diff * diff;
            ref_sq += h_sg_ref[static_cast<size_t>(t)] * h_sg_ref[static_cast<size_t>(t)];
        }
        const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        if (rel_l2 > 1e-6 || max_abs > 1e-3) {
            std::fprintf(stderr, "FAIL mul_bf16_with_shgate_bf16 shgate: max_abs=%.3e rel_l2=%.3e\n", max_abs, rel_l2);
            std::exit(1);
        }
        // Fail-closed checks
        if (c.n_in == 2048 && c.rows == 129) {
            if (dtc.mul_bf16_with_shgate_bf16(blas, d_w, c.n_in, c.n_out, d_s, d_x_bf16 + 1,
                                              d_y_got, d_sg_got, c.rows - 1, st)) {
                fail("mul_bf16_with_shgate_bf16 accepted misaligned x_bf16");
            }
            if (dtc.mul_bf16_with_shgate_bf16(blas, d_w, c.n_in, c.n_out, d_s, d_x_bf16,
                                              d_y_got, d_sg_got, 16, st)) {
                fail("mul_bf16_with_shgate_bf16 accepted n < 32");
            }
        }
        cudaFree(d_w);
        cudaFree(d_s_base);
        cudaFree(d_x_bf16);
        cudaFree(d_x_f32);
        cudaFree(d_y_ref);
        cudaFree(d_y_got);
        cudaFree(d_sg_got);
    }

    // 10b: Per-segment epi_override (seg0=StoreBF16, seg1=Store FP32) + mul_q8_prepared(out_bf16=true)
    {
        constexpr int n_in = 512;
        constexpr int n_out0 = 256;
        constexpr int n_out1 = 64;
        constexpr int ntok = 129;
        std::vector<BlockQ8_0> h_q0, h_q1;
        make_q8_0(make_randn(static_cast<size_t>(n_out0) * n_in, rng, 0.7f), n_out0, n_in, h_q0);
        make_q8_0(make_randn(static_cast<size_t>(n_out1) * n_in, rng, 0.7f), n_out1, n_in, h_q1);
        void* d_q0 = d_upload(h_q0);
        void* d_q1 = d_upload(h_q1);
        uint8_t* d_p0 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out0, n_in));
        uint8_t* d_p1 = d_alloc<uint8_t>(prefill_q8::q8_planes_bytes(n_out1, n_in));
        prefill_q8::repack_q8_0_to_planes(d_q0, n_out0, n_in, d_p0, st);
        prefill_q8::repack_q8_0_to_planes(d_q1, n_out1, n_in, d_p1, st);
        float* d_x = d_upload(make_randn(static_cast<size_t>(ntok) * n_in, rng, 0.9f));
        float* d_y0_ref = d_alloc<float>(static_cast<size_t>(ntok) * n_out0);
        float* d_y1_ref = d_alloc<float>(static_cast<size_t>(ntok) * n_out1);
        float* d_y0_bf16 = d_alloc<float>(static_cast<size_t>(ntok) * n_out0);
        float* d_y1_f32 = d_alloc<float>(static_cast<size_t>(ntok) * n_out1);

        const void* ws[2] = {d_p0, d_p1};
        const float scs[2] = {1.0f, 0.5f};
        const int outs[2] = {n_out0, n_out1};
        float* ys_ref[2] = {d_y0_ref, d_y1_ref};
        float* ys_mix[2] = {d_y0_bf16, d_y1_f32};
        const bool seg_bf16[2] = {true, false};

        if (!dtc.mul_q8_planes_multi(ws, scs, outs, ys_ref, 2, n_in, d_x, ntok, st)) {
            fail("mul_q8_planes_multi ref failed in 10b");
        }
        if (!dtc.mul_q8_planes_multi(ws, scs, outs, ys_mix, 2, n_in, d_x, ntok, st, seg_bf16)) {
            fail("mul_q8_planes_multi mixed seg_bf16 failed");
        }
        ck(cudaStreamSynchronize(st), "sync multi seg_bf16");
        const auto h_y0_ref = d_download(d_y0_ref, static_cast<size_t>(ntok) * n_out0);
        std::vector<uint16_t> h_y0_ref_bf16(h_y0_ref.size());
        for (size_t i = 0; i < h_y0_ref.size(); ++i) h_y0_ref_bf16[i] = f32_to_bf16_rne(h_y0_ref[i]);
        verify_u16_bit_exact(d_download(reinterpret_cast<const uint16_t*>(d_y0_bf16), h_y0_ref.size()),
                             h_y0_ref_bf16, "multi seg_bf16 seg0 (StoreBF16)");
        verify_f32_bit_exact(d_download(d_y1_f32, static_cast<size_t>(ntok) * n_out1),
                             d_download(d_y1_ref, static_cast<size_t>(ntok) * n_out1),
                             "multi seg_bf16 seg1 (FP32 Store)");

        // mul_q8_planes_multi_prepared with seg_bf16 + mul_q8_prepared(out_bf16=true)
        void* act = dtc.prepare_q8_act(ntok, n_in, n_out0, st);
        prefill_q8::quantize_f32(d_x, ntok, n_in, n_in, act, st);
        ck(cudaMemsetAsync(d_y0_bf16, 0xA5, static_cast<size_t>(ntok) * n_out0 * sizeof(float), st), "poison y0");
        ck(cudaMemsetAsync(d_y1_f32, 0xA5, static_cast<size_t>(ntok) * n_out1 * sizeof(float), st), "poison y1");
        if (!dtc.mul_q8_planes_multi_prepared(ws, scs, outs, ys_mix, 2, n_in, ntok, st, seg_bf16)) {
            fail("mul_q8_planes_multi_prepared mixed seg_bf16 failed");
        }
        ck(cudaStreamSynchronize(st), "sync multi_prepared seg_bf16");
        verify_u16_bit_exact(d_download(reinterpret_cast<const uint16_t*>(d_y0_bf16), h_y0_ref.size()),
                             h_y0_ref_bf16, "multi_prepared seg_bf16 seg0");
        verify_f32_bit_exact(d_download(d_y1_f32, static_cast<size_t>(ntok) * n_out1),
                             d_download(d_y1_ref, static_cast<size_t>(ntok) * n_out1),
                             "multi_prepared seg_bf16 seg1");

        ck(cudaMemsetAsync(d_y0_bf16, 0x5A, static_cast<size_t>(ntok) * n_out0 * sizeof(float), st), "poison y0 single");
        if (!dtc.mul_q8_prepared(static_cast<int>(prefill_q8::kTypeQ8Planes), d_p0, 1.0f, n_in, n_out0,
                                 d_y0_bf16, ntok, st, nullptr, /*out_bf16=*/true)) {
            fail("mul_q8_prepared(out_bf16=true) failed");
        }
        ck(cudaStreamSynchronize(st), "sync mul_q8_prepared out_bf16");
        verify_u16_bit_exact(d_download(reinterpret_cast<const uint16_t*>(d_y0_bf16), h_y0_ref.size()),
                             h_y0_ref_bf16, "mul_q8_prepared out_bf16=true");

        cudaFree(d_q0);
        cudaFree(d_q1);
        cudaFree(d_p0);
        cudaFree(d_p1);
        cudaFree(d_x);
        cudaFree(d_y0_ref);
        cudaFree(d_y1_ref);
        cudaFree(d_y0_bf16);
        cudaFree(d_y1_f32);
    }

    blas_destroy(blas);
    std::printf("[PASS] test_dense_tc_bf16_prefill (mul_bf16_with_shgate_bf16 rel_l2=%.2e, per-seg StoreBF16+Store 0-ULP)\n",
                worst_rel_l2);
}

// ============================================================================
// Test 11: GDN prompt BF16 input (q4_gdn_prompt_fused[_q8p]_bf16)
// ============================================================================
void test_gdn_prompt_bf16(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    constexpr float eps = 1e-6f;
    q4_gdn_prompt_override(1);

    for (int v_heads : {32, 48}) {
        const int d_inner = v_heads * s_dim;
        const int conv_dim = 2 * k_heads * s_dim + d_inner;
        const int qkv_stride = conv_dim + d_inner;
        const int ab_stride = 2 * v_heads;

        const auto h_cw = make_randn(static_cast<size_t>(conv_dim) * 4u, rng, 0.3f);
        const auto h_dt = make_randn(static_cast<size_t>(v_heads), rng, 0.4f);
        auto h_a = make_randn(static_cast<size_t>(v_heads), rng, 0.25f);
        for (float& x : h_a) x = -std::fabs(x) - 0.05f;
        const auto h_on = make_randn(static_cast<size_t>(s_dim), rng, 0.8f);

        float* d_cw = d_upload(h_cw);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_on);

        for (bool sigmoid_gate : {true, false}) {
            for (int rows : {16, 129, 256}) {
                const auto h_qg_raw = make_randn(static_cast<size_t>(rows) * qkv_stride, rng, 0.45f);
                std::vector<uint16_t> h_qg_bf16(h_qg_raw.size());
                std::vector<float> h_qg_f32(h_qg_raw.size());
                for (size_t i = 0; i < h_qg_raw.size(); ++i) {
                    h_qg_bf16[i] = f32_to_bf16_rne(h_qg_raw[i]);
                    h_qg_f32[i] = bf16_to_f32_bits(h_qg_bf16[i]);
                }
                const auto h_ba = make_randn(static_cast<size_t>(rows) * ab_stride, rng, 0.4f);
                const auto h_hist0 = make_randn(static_cast<size_t>(conv_dim) * 3u, rng, 0.35f);
                const auto h_state0 = make_randn(static_cast<size_t>(v_heads) * s_dim * s_dim, rng, 0.15f);

                const size_t wbytes = q4_gdn_prompt_work_bytes(rows, v_heads);
                const size_t act_b = prefill_q8::act_bytes(rows, d_inner);

                float* d_qg_f32 = d_upload(h_qg_f32);
                uint16_t* d_qg_bf16 = d_upload(h_qg_bf16);
                float* d_ba = d_upload(h_ba);
                float* d_hist_ref = d_upload(h_hist0);
                float* d_state_ref = d_upload(h_state0);
                float* d_hist_got = d_upload(h_hist0);
                float* d_state_got = d_upload(h_state0);
                float* d_hist_f32 = d_upload(h_hist0);
                float* d_state_f32 = d_upload(h_state0);
                float* d_gate_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                float* d_beta_tmp = d_alloc<float>(static_cast<size_t>(rows) * v_heads);
                float* d_work = d_alloc<float>((wbytes + sizeof(float) - 1u) / sizeof(float));
                float* d_out_ref = d_alloc<float>(static_cast<size_t>(rows) * d_inner);
                float* d_out_got = d_alloc<float>(static_cast<size_t>(rows) * d_inner);
                uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
                uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

                ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison gdn_bf16 ref");
                ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison gdn_bf16 got");

                if (!q4_gdn_prompt_fused(d_qg_f32, qkv_stride, d_qg_f32 + conv_dim, qkv_stride,
                                         d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_ref, d_dt, d_a,
                                         d_state_ref, d_on, d_out_ref, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                         s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused ref failed");
                }
                prefill_q8::quantize_f32(d_out_ref, rows, d_inner, d_inner, d_act_ref, st);

                if (!q4_gdn_prompt_fused_q8p_bf16(d_qg_bf16, qkv_stride, d_qg_bf16 + conv_dim, qkv_stride,
                                                  d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_got, d_dt, d_a,
                                                  d_state_got, d_on, d_act_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                                  s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_q8p_bf16 failed");
                }
                if (!q4_gdn_prompt_fused_bf16(d_qg_bf16, qkv_stride, d_qg_bf16 + conv_dim, qkv_stride,
                                              d_ba + v_heads, d_ba, ab_stride, d_cw, d_hist_f32, d_dt, d_a,
                                              d_state_f32, d_on, d_out_got, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                                              s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st)) {
                    fail("q4_gdn_prompt_fused_bf16 failed");
                }
                ck(cudaStreamSynchronize(st), "sync gdn bf16");

                char tag[128];
                std::snprintf(tag, sizeof(tag), "gdn_bf16 hv=%d sig=%d rows=%d", v_heads, (int) sigmoid_gate, rows);
                verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), rows, d_inner, tag);
                verify_f32_bit_exact(d_download(d_out_got, static_cast<size_t>(rows) * d_inner),
                                     d_download(d_out_ref, static_cast<size_t>(rows) * d_inner), tag);
                verify_f32_bit_exact(d_download(d_hist_got, h_hist0.size()),
                                     d_download(d_hist_ref, h_hist0.size()), tag);
                verify_f32_bit_exact(d_download(d_state_got, h_state0.size()),
                                     d_download(d_state_ref, h_state0.size()), tag);
                verify_f32_bit_exact(d_download(d_hist_f32, h_hist0.size()),
                                     d_download(d_hist_ref, h_hist0.size()), tag);
                verify_f32_bit_exact(d_download(d_state_f32, h_state0.size()),
                                     d_download(d_state_ref, h_state0.size()), tag);

                cudaFree(d_qg_f32);
                cudaFree(d_qg_bf16);
                cudaFree(d_ba);
                cudaFree(d_hist_ref);
                cudaFree(d_state_ref);
                cudaFree(d_hist_got);
                cudaFree(d_state_got);
                cudaFree(d_hist_f32);
                cudaFree(d_state_f32);
                cudaFree(d_gate_tmp);
                cudaFree(d_beta_tmp);
                cudaFree(d_work);
                cudaFree(d_out_ref);
                cudaFree(d_out_got);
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
    std::printf("[PASS] test_gdn_prompt_bf16 (0-ULP bitwise q8p_bf16 + fused_bf16, HV=32/48, sigmoid+SiLU, conv_hist+state)\n");
}

// ============================================================================
// Test 12: QSA BF16 prefill consumers
//   - q4_head_norm_rope_bf16 vs bf16->f32 + head_norm_rope (0-ULP)
//   - q4_mul_sigmoid_bf16_gate vs bf16->f32 + mul_sigmoid (0-ULP)
//   - q4_qsa_attend_v3(..., qg_bf16=true) on Q8 & NVFP4 KV (direct q8p & FP32 out, chunked off > 0)
// ============================================================================
void test_qsa_bf16_consumers(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_rot = 64;
    constexpr int n_kv = 2;
    constexpr int n_head = 16;
    constexpr int hq = n_head * dim;
    constexpr float theta_scale = 0.70710678f;
    constexpr float eps = 1e-6f;

    // 12a: q4_head_norm_rope_bf16 (fast dim=256 token-level warp-per-head + generic fallback) + q4_mul_sigmoid_bf16_gate
    {
        // input_mode: 0 = randn, 1 = guaranteed non-zero (for eps == 0.0f), 2 = mixed/all -0.0f/+0.0f/signed values
        auto run_rope_case = [&](int c_dim, int heads, int c_n_rot, int x_stride, int rows,
                                 bool with_w, bool with_freq, bool with_axes, bool with_at, int sections,
                                 int64_t pos, bool also_test_gate, float c_eps = 1e-6f, int input_mode = 0) {
            const size_t x_elems = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(x_stride);
            const size_t y_elems = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(c_dim);
            std::vector<uint16_t> h_x_bf16(x_elems);
            std::vector<float> h_x_f32(x_elems);
            if (input_mode == 2) {
                for (size_t i = 0; i < x_elems; ++i) {
                    uint16_t b = 0x8000u;  // -0.0f in BF16
                    if (i >= x_elems / 2u) {
                        switch (i % 6u) {
                            case 0: b = 0x8000u; break;                    // -0.0f
                            case 1: b = 0x0000u; break;                    // +0.0f
                            case 2: b = f32_to_bf16_rne(1.25f); break;
                            case 3: b = f32_to_bf16_rne(-1.25f); break;
                            case 4: b = 0x8000u; break;                    // -0.0f
                            default: b = f32_to_bf16_rne(-0.5f); break;
                        }
                    }
                    h_x_bf16[i] = b;
                    h_x_f32[i] = bf16_to_f32_bits(b);
                }
            } else {
                const auto h_x_raw = make_randn(x_elems, rng, 1.1f);
                for (size_t i = 0; i < x_elems; ++i) {
                    float val = h_x_raw[i];
                    if (input_mode == 1 && std::fabs(val) < 0.25f) val = (val < 0.0f) ? -0.5f : 0.5f;
                    h_x_bf16[i] = f32_to_bf16_rne(val);
                    h_x_f32[i] = bf16_to_f32_bits(h_x_bf16[i]);
                }
            }
            uint16_t* d_x_bf16 = d_upload(h_x_bf16);
            float* d_x_f32 = d_upload(h_x_f32);
            float* d_y_ref = d_alloc<float>(y_elems);
            float* d_y_got = d_alloc<float>(y_elems);

            float* d_w = nullptr;
            if (with_w) {
                d_w = d_upload(make_randn(static_cast<size_t>(c_dim), rng, 0.9f));
            }
            float* d_freq = nullptr;
            const int abs_rot = std::abs(c_n_rot);
            if (with_freq && abs_rot > 0) {
                std::vector<float> h_freq(static_cast<size_t>((abs_rot + 1) / 2));
                for (size_t j = 0; j < h_freq.size(); ++j) {
                    h_freq[j] = 0.5f + 0.03f * static_cast<float>(j) + 0.05f * std::fabs(randn(rng, 1.0f));
                }
                d_freq = d_upload(h_freq);
            }
            int32_t* d_axes = nullptr;
            if (with_axes) {
                std::vector<int32_t> h_axes(static_cast<size_t>(rows) * 3u);
                for (int r = 0; r < rows; ++r) {
                    h_axes[static_cast<size_t>(r) * 3u + 0u] = static_cast<int32_t>(pos + r);
                    h_axes[static_cast<size_t>(r) * 3u + 1u] = static_cast<int32_t>(pos + (r * 3) / 2 + 5);
                    h_axes[static_cast<size_t>(r) * 3u + 2u] = static_cast<int32_t>(pos + (r % 11) + 19);
                }
                d_axes = d_upload(h_axes);
            }
            long long* d_at = nullptr;
            if (with_at) {
                const std::vector<long long> h_at{pos + 12345LL};
                d_at = d_upload(h_at);
            }

            head_norm_rope(d_x_f32, x_stride, d_w, d_y_ref, c_dim, heads, c_n_rot, theta_scale, pos, rows, c_eps, st,
                           d_freq, d_axes, sections, d_at);
            q4_head_norm_rope_bf16(d_x_bf16, x_stride, d_w, d_y_got, c_dim, heads, c_n_rot, theta_scale, pos, rows,
                                   c_eps, st, d_freq, d_axes, sections, d_at);
            ck(cudaStreamSynchronize(st), "sync head_norm_rope_bf16");
            char tag[224];
            std::snprintf(tag, sizeof(tag),
                          "head_norm_rope_bf16 d=%d h=%d rot=%d str=%d rows=%d w=%d f=%d ax=%d at=%d eps=%.1e pos=%lld m=%d",
                          c_dim, heads, c_n_rot, x_stride, rows, with_w ? 1 : 0, with_freq ? 1 : 0,
                          with_axes ? 1 : 0, with_at ? 1 : 0, static_cast<double>(c_eps),
                          static_cast<long long>(pos), input_mode);
            verify_f32_bit_exact(d_download(d_y_got, y_elems), d_download(d_y_ref, y_elems), tag);

            if (also_test_gate) {
                const auto h_att = make_randn(y_elems, rng, 0.8f);
                float* d_a_ref = d_upload(h_att);
                float* d_a_got = d_upload(h_att);
                mul_sigmoid(d_a_ref, d_x_f32 + c_dim, c_dim, rows * heads, 2 * c_dim, false, st);
                q4_mul_sigmoid_bf16_gate(d_a_got, d_x_bf16 + c_dim, c_dim, rows * heads, 2 * c_dim, st);
                ck(cudaStreamSynchronize(st), "sync mul_sigmoid_bf16_gate");
                std::snprintf(tag, sizeof(tag), "mul_sigmoid_bf16_gate rows=%d", rows);
                verify_f32_bit_exact(d_download(d_a_got, y_elems), d_download(d_a_ref, y_elems), tag);
                cudaFree(d_a_ref);
                cudaFree(d_a_got);
            }

            if (d_w) cudaFree(d_w);
            if (d_freq) cudaFree(d_freq);
            if (d_axes) cudaFree(d_axes);
            if (d_at) cudaFree(d_at);
            cudaFree(d_x_bf16);
            cudaFree(d_x_f32);
            cudaFree(d_y_ref);
            cudaFree(d_y_got);
        };

        // Qwen4 production shape: dim=256, n_head=16 / n_kv=2, n_rot=64, rows in {1, 17, 129, 2048},
        // x_stride in {dim, 2*dim}, w != nullptr & w == nullptr.
        for (int heads : {n_kv, n_head}) {
            for (int x_stride : {dim, 2 * dim}) {
                for (int rows : {1, 17, 129, 2048}) {
                    const int64_t pos = (rows == 129) ? 4096 : (rows == 2048 ? 65536 : 17);
                    const bool gate = (heads == n_head && x_stride == 2 * dim && rows <= 129);
                    run_rope_case(dim, heads, n_rot, x_stride, rows, /*with_w=*/true, false, false, false, 1, pos,
                                  gate);
                    if (rows == 17 || rows == 129) {
                        run_rope_case(dim, heads, n_rot, x_stride, rows, /*with_w=*/false, false, false, false, 1,
                                      pos, false);
                    }
                }
            }
        }
        // Optional modes on dim=256 fast path: M-RoPE axes, freq scaling, device `at`, combined, non-64 n_rot,
        // heads=1 (warps=1 8-iter s_w load), uneven heads>8 (9, 13), large pos > 2^24, eps < 0 / == 0, -0.0f @ pos=0.
        run_rope_case(dim, n_head, n_rot, 2 * dim, 129, true, false, true, false, 16, 4096, false);
        run_rope_case(dim, n_kv, n_rot, dim, 17, false, false, true, false, 8, 99, false);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 129, true, true, false, false, 1, 2048, false);
        run_rope_case(dim, n_kv, n_rot, dim, 17, true, false, false, true, 1, 7, false);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 64, false, true, true, true, 16, 512, false);
        run_rope_case(dim, n_head, 128, 2 * dim, 17, true, true, false, false, 1, 1024, false);
        run_rope_case(dim, 3, 48, dim, 17, true, false, true, true, 12, 33, false);
        run_rope_case(dim, 1, n_rot, dim, 17, true, false, false, false, 1, 77, false);
        run_rope_case(dim, 1, 256, dim, 17, false, false, false, false, 1, 77, false);
        run_rope_case(dim, 9, n_rot, 2 * dim, 17, true, false, false, false, 1, 321, false);
        run_rope_case(dim, 13, n_rot, dim, 17, true, true, false, false, 1, 654, false);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 17, true, false, false, false, 1, 20000000LL, false);
        run_rope_case(dim, n_kv, n_rot, dim, 17, true, false, false, true, 1, 20000000LL, false);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 17, true, false, false, false, 1, 17, false, -1.0f, 0);
        run_rope_case(dim, n_kv, 128, dim, 17, false, false, false, false, 1, 17, false, -1.0f, 0);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 17, true, false, false, false, 1, 17, false, 0.0f, 1);
        run_rope_case(dim, n_kv, n_rot, dim, 17, false, false, false, false, 1, 17, false, 0.0f, 1);
        run_rope_case(dim, n_head, n_rot, 2 * dim, 17, true, false, false, false, 1, 0, false, eps, 2);
        run_rope_case(dim, n_kv, 48, dim, 17, false, false, false, false, 1, 0, false, -1.0f, 2);
        // dim=256 generic fallback triggers: n_rot == 0, odd n_rot (63, 65), and n_rot < 0 (-64 LLAMA_ROPE_TYPE_NORM).
        run_rope_case(dim, n_head, 0, 2 * dim, 17, true, false, false, false, 1, 17, false);
        run_rope_case(dim, n_kv, 0, dim, 17, false, false, false, false, 1, 17, false, -1.0f, 0);
        run_rope_case(dim, n_head, 63, 2 * dim, 17, true, false, false, false, 1, 4096, false);
        run_rope_case(dim, n_kv, 65, dim, 17, false, true, false, false, 1, 99, false);
        run_rope_case(dim, n_head, -64, 2 * dim, 17, true, true, true, true, 16, 4096, false);
        run_rope_case(dim, n_kv, -64, dim, 17, false, false, false, false, 1, 0, false, -1.0f, 2);
        // Non-256 generic fallback: dim=128 (positive, negative LLAMA_ROPE_TYPE_NORM, eps<0, eps==0).
        run_rope_case(128, n_head, n_rot, 2 * 128, 129, true, false, false, false, 1, 4096, false);
        run_rope_case(128, n_kv, n_rot, 128, 17, false, true, true, true, 16, 123, false);
        run_rope_case(128, n_head, -64, 2 * 128, 17, true, false, false, false, 1, 512, false);
        run_rope_case(128, n_kv, -64, 128, 17, false, false, false, false, 1, 17, false, -1.0f, 0);
        run_rope_case(128, n_kv, n_rot, 128, 17, true, false, false, false, 1, 17, false, 0.0f, 1);

        // Regression test: rows > 65535 (CUDA grid.y hardware limit) must succeed with 0-ULP parity.
        {
            constexpr int big_rows = 65536;
            constexpr int big_n = 16;
            constexpr int big_g_stride = 32;
            const size_t y_n = static_cast<size_t>(big_rows) * big_n;
            const size_t g_n = static_cast<size_t>(big_rows) * big_g_stride;
            std::vector<float> h_y(y_n);
            std::vector<uint16_t> h_g_bf16(g_n);
            std::vector<float> h_g_f32(g_n);
            for (size_t i = 0; i < y_n; ++i) {
                h_y[i] = static_cast<float>(static_cast<int>(i % 97u) - 48) * 0.05f;
            }
            for (size_t i = 0; i < g_n; ++i) {
                const uint16_t b = f32_to_bf16_rne(static_cast<float>(static_cast<int>(i % 131u) - 65) * 0.04f);
                h_g_bf16[i] = b;
                h_g_f32[i] = bf16_to_f32_bits(b);
            }
            float* d_y_ref = d_upload(h_y);
            float* d_y_got = d_upload(h_y);
            float* d_g_f32 = d_upload(h_g_f32);
            uint16_t* d_g_bf16 = d_upload(h_g_bf16);
            mul_sigmoid(d_y_ref, d_g_f32 + big_n, big_n, big_rows, big_g_stride, false, st);
            q4_mul_sigmoid_bf16_gate(d_y_got, d_g_bf16 + big_n, big_n, big_rows, big_g_stride, st);
            ck(cudaStreamSynchronize(st), "sync mul_sigmoid_bf16_gate rows=65536");
            verify_f32_bit_exact(d_download(d_y_got, y_n), d_download(d_y_ref, y_n),
                                 "mul_sigmoid_bf16_gate rows=65536");
            cudaFree(d_y_ref);
            cudaFree(d_y_got);
            cudaFree(d_g_f32);
            cudaFree(d_g_bf16);
        }
    }

    // 12b: q4_qsa_attend_v3(..., qg_bf16=true) on both Q8 and NVFP4 KV (direct q8p & FP32 out, chunked)
    {
        constexpr int kv_rows = 512;
        constexpr int sel_cap = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
        const size_t kv_elems = static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv * dim);
        float* d_kf = d_upload(make_randn(kv_elems, rng, 0.7f));
        float* d_vf = d_upload(make_randn(kv_elems, rng, 0.6f));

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
        ck(cudaStreamSynchronize(st), "sync qsa bf16 kv");

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        q4_qsa_pair_q8_override(1);
        q4_qsa_pair_nvfp4_override(1);

        const int total_rows = 130;   // chunked: 64 + 66
        const int chunks[2] = {64, 66};
        const auto h_q = make_randn(static_cast<size_t>(total_rows) * hq, rng, 0.8f);
        const auto h_qg_raw = make_randn(static_cast<size_t>(total_rows) * (2 * hq), rng, 1.0f);
        std::vector<uint16_t> h_qg_bf16(h_qg_raw.size());
        std::vector<float> h_qg_f32(h_qg_raw.size());
        for (size_t i = 0; i < h_qg_raw.size(); ++i) {
            h_qg_bf16[i] = f32_to_bf16_rne(h_qg_raw[i]);
            h_qg_f32[i] = bf16_to_f32_bits(h_qg_bf16[i]);
        }
        std::vector<int32_t> h_sel_ids(static_cast<size_t>(total_rows) * sel_cap, 0);
        std::vector<int32_t> h_sel_cnt(static_cast<size_t>(total_rows), 0);
        for (int r = 0; r < total_rows; ++r) {
            const int cnt = 48 + (r % 64);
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
        float* d_qg_f32 = d_upload(h_qg_f32);
        uint16_t* d_qg_bf16 = d_upload(h_qg_bf16);
        int32_t* d_sel_ids = d_upload(h_sel_ids);
        int32_t* d_sel_cnt = d_upload(h_sel_cnt);
        float* d_part = d_alloc<float>(static_cast<size_t>(total_rows) * 1024u);
        float* d_out_ref = d_alloc<float>(static_cast<size_t>(total_rows) * hq);
        float* d_out_got = d_alloc<float>(static_cast<size_t>(total_rows) * hq);
        const size_t act_b = prefill_q8::act_bytes(total_rows, hq);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

        for (bool use_nvfp4 : {false, true}) {
            ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison qsa_bf16 ref");
            ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison qsa_bf16 got");
            int off = 0;
            for (int m : chunks) {
                const float* qg_ref_sub = d_qg_f32 + static_cast<size_t>(off) * (2 * hq);
                const float* qg_bf16_sub =
                    reinterpret_cast<const float*>(d_qg_bf16 + static_cast<size_t>(off) * (2 * hq));
                const bool ok_ref = use_nvfp4
                    ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_out_ref + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_ref_sub, nullptr, kv_rows)
                    : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                       nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_out_ref + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_ref_sub, nullptr, kv_rows);
                const bool ok_f32 = use_nvfp4
                    ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_out_got + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_bf16_sub, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, nullptr, 0, 0, /*qg_bf16=*/true)
                    : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                       nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, d_out_got + static_cast<size_t>(off) * hq, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_bf16_sub, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, nullptr, 0, 0, /*qg_bf16=*/true);
                const bool ok_q8p = use_nvfp4
                    ? q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       d_knv4, d_vnv4, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, nullptr, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_bf16_sub, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, d_act_got, total_rows, off, /*qg_bf16=*/true)
                    : q4_qsa_attend_v3(d_q + static_cast<size_t>(off) * hq, nullptr, nullptr, kq8, vq8,
                                       nullptr, nullptr, d_sel_ids + static_cast<size_t>(off) * sel_cap, sel_cap,
                                       d_sel_cnt + off, nullptr, d_part,
                                       static_cast<size_t>(total_rows) * 1024u, dim, n_head, n_kv, m, scale, 0, st,
                                       qg_bf16_sub, nullptr, kv_rows
#if defined(STRATA_POLY_HAS_KV_COW)
                                       , nullptr
#endif
                                       , /*sel_sorted=*/true, d_act_got, total_rows, off, /*qg_bf16=*/true);
                if (!ok_ref || !ok_f32 || !ok_q8p) fail("q4_qsa_attend_v3 qg_bf16 returned false");
                off += m;
            }
            prefill_q8::quantize_f32(d_out_ref, total_rows, hq, hq, d_act_ref, st);
            prefill_q8::zero_act_scale_tail(d_act_got, total_rows, hq, st);
            ck(cudaStreamSynchronize(st), "sync qsa qg_bf16");

            char tag[128];
            std::snprintf(tag, sizeof(tag), "qsa_v3 qg_bf16 fmt=%s", use_nvfp4 ? "nvfp4" : "q8");
            verify_f32_bit_exact(d_download(d_out_got, static_cast<size_t>(total_rows) * hq),
                                 d_download(d_out_ref, static_cast<size_t>(total_rows) * hq), tag);
            verify_q8_act_bit_exact(d_download(d_act_got, act_b), d_download(d_act_ref, act_b), total_rows, hq, tag);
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
        cudaFree(d_q);
        cudaFree(d_qg_f32);
        cudaFree(d_qg_bf16);
        cudaFree(d_sel_ids);
        cudaFree(d_sel_cnt);
        cudaFree(d_part);
        cudaFree(d_out_ref);
        cudaFree(d_out_got);
        cudaFree(d_act_ref);
        cudaFree(d_act_got);
    }

    std::printf("[PASS] test_qsa_bf16_consumers (0-ULP head_norm_rope_bf16, mul_sigmoid_bf16_gate, qsa_v3 qg_bf16 q8+nvfp4)\n");
}

// ============================================================================
// Test 13: Universal SM80+ Fused GR Residual + RMSNorm + Q8_Planes + Inline 4-Row Q8_0 Inject
//   - q4_gr_norm_rs_q8_planes_inject (FP32 r with/without block_out)
//   - q4_gr_norm_rs_q8_planes_bf16_inject (all 4 modes: r_f32_init, BF16 bo, FP32 bo, live r_bf16)
//   - Parity vs q4_gr_norm_rs_q8_planes[_bf16] + prefill_q8::gemm_q8_0 + CPU FP64 Q8_0 x q8_act
//   - rows in {1, 33, 128, 1024}, w_inject_scale in {1.0f, 0.75f}, zero rows, large/small dynamic range
//   - Invalid / misaligned / wrong n_embd or hc fail-closed checks
// ============================================================================
std::vector<float> cpu_q8_0_act_dot_ref(const std::vector<uint8_t>& q8_act, const std::vector<BlockQ8_0>& w_q8,
                                        float w_scale, int rows, int cols, int n_out) {
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t sc_off = (code_bytes + 15u) & ~size_t(15u);
    const int nb = cols >> 5;
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const int8_t* codes = reinterpret_cast<const int8_t*>(q8_act.data());
    const float* scales = reinterpret_cast<const float*>(q8_act.data() + sc_off);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(n_out), 0.0f);
    for (int t = 0; t < rows; ++t) {
        const int8_t* a_row = codes + static_cast<size_t>(t) * static_cast<size_t>(cols);
        for (int j = 0; j < n_out; ++j) {
            double acc = 0.0;
            for (int kb = 0; kb < nb; ++kb) {
                const BlockQ8_0& blk = w_q8[static_cast<size_t>(j) * static_cast<size_t>(nb) + static_cast<size_t>(kb)];
                __half wh{};
                std::memcpy(&wh, &blk.d, 2);
                const double wd = static_cast<double>(__half2float(wh));
                const double ad = static_cast<double>(scales[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) +
                                                             static_cast<size_t>(t)]);
                int32_t dp = 0;
                const int8_t* ab = a_row + static_cast<size_t>(kb) * 32u;
                for (int m = 0; m < 32; ++m) dp += static_cast<int32_t>(ab[m]) * static_cast<int32_t>(blk.qs[m]);
                acc += static_cast<double>(dp) * ad * wd;
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(n_out) + static_cast<size_t>(j)] =
                static_cast<float>(acc * static_cast<double>(w_scale));
        }
    }
    return out;
}

void verify_inj_parity(const std::vector<float>& got, const std::vector<float>& ref,
                       double max_abs_lim, double rel_l2_lim,
                       double& worst_abs, double& worst_rel, const char* tag) {
    if (got.size() != ref.size()) fail("verify_inj_parity: size mismatch");
    double max_abs = 0.0;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite at idx %zu: got=%g ref=%g\n", tag, i, got[i], ref[i]);
            std::exit(1);
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::fabs(d));
        err_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    worst_abs = std::max(worst_abs, max_abs);
    worst_rel = std::max(worst_rel, rel_l2);
    if (max_abs > max_abs_lim || rel_l2 > rel_l2_lim) {
        std::fprintf(stderr, "FAIL %s: out_inj parity exceeded max_abs=%.3e (lim %.1e) rel_l2=%.3e (lim %.1e)\n",
                     tag, max_abs, max_abs_lim, rel_l2, rel_l2_lim);
        std::exit(1);
    }
}

void test_gr_norm_inject_fuse(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_dim = n_embd * hc;
    constexpr float eps = 1e-6f;

    const auto h_wnorm = make_randn(static_cast<size_t>(hc_dim), rng, 0.9f);
    const auto h_winj_f = make_randn(static_cast<size_t>(hc) * static_cast<size_t>(hc_dim), rng, 0.25f);
    std::vector<BlockQ8_0> h_winj_q8;
    make_q8_0(h_winj_f, hc, hc_dim, h_winj_q8);

    float* d_wnorm = d_upload(h_wnorm);
    BlockQ8_0* d_winj = d_upload(h_winj_q8);

    double worst_abs_gpu = 0.0, worst_rel_gpu = 0.0;
    double worst_abs_cpu = 0.0, worst_rel_cpu = 0.0;

    for (int rows : {1, 33, 128, 1024}) {
        const size_t r_elems = static_cast<size_t>(rows) * hc_dim;
        const size_t bo_elems = static_cast<size_t>(rows) * n_embd;
        const size_t rs_elems = static_cast<size_t>(rows) * hc;
        const size_t act_b = prefill_q8::act_bytes(rows, hc_dim);

        auto h_r_f32 = make_randn(r_elems, rng, 0.9f);
        auto h_bo_f32 = make_randn(bo_elems, rng, 0.7f);
        const auto h_pinj = make_randn(rs_elems, rng, 1.1f);

        // Edge rows for rows >= 33: all-zero row, huge dynamic range row, tiny dynamic range row, zero 32-elem block.
        const bool has_edge_rows = (rows >= 33);
        if (has_edge_rows) {
            std::fill_n(&h_r_f32[0], hc_dim, 0.0f);
            std::fill_n(&h_bo_f32[0], n_embd, 0.0f);
            for (int i = 0; i < hc_dim; ++i) h_r_f32[static_cast<size_t>(1) * hc_dim + i] *= 1.0e4f;
            for (int i = 0; i < n_embd; ++i) h_bo_f32[static_cast<size_t>(1) * n_embd + i] *= 1.0e4f;
            for (int i = 0; i < hc_dim; ++i) h_r_f32[static_cast<size_t>(2) * hc_dim + i] *= 1.0e-4f;
            for (int i = 0; i < n_embd; ++i) h_bo_f32[static_cast<size_t>(2) * n_embd + i] *= 1.0e-4f;
            for (int c = 0; c < hc; ++c) {
                std::fill_n(&h_r_f32[static_cast<size_t>(3) * hc_dim + static_cast<size_t>(c) * n_embd + 96u], 32u,
                            0.0f);
            }
            std::fill_n(&h_bo_f32[static_cast<size_t>(3) * n_embd + 96u], 32u, 0.0f);
        }

        std::vector<uint16_t> h_r_bf16(r_elems);
        for (size_t i = 0; i < r_elems; ++i) h_r_bf16[i] = f32_to_bf16_rne(h_r_f32[i]);
        std::vector<uint16_t> h_bo_bf16(bo_elems);
        for (size_t i = 0; i < bo_elems; ++i) h_bo_bf16[i] = f32_to_bf16_rne(h_bo_f32[i]);

        float* d_r_init = d_upload(h_r_f32);
        float* d_r_ref = d_alloc<float>(r_elems);
        float* d_r_got = d_alloc<float>(r_elems);
        uint16_t* d_r_bf16_ref = d_alloc<uint16_t>(r_elems);
        uint16_t* d_r_bf16_got = d_alloc<uint16_t>(r_elems);
        float* d_bo_f32 = d_upload(h_bo_f32);
        uint16_t* d_bo_bf16 = d_upload(h_bo_bf16);
        float* d_pinj = d_upload(h_pinj);
        float* d_rs_ref = d_alloc<float>(rs_elems);
        float* d_rs_got = d_alloc<float>(rs_elems);
        float* d_inj_ref = d_alloc<float>(rs_elems);
        float* d_inj_got = d_alloc<float>(rs_elems);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

        for (float w_scale : {1.0f, 0.75f}) {
            // 13a: FP32 residual (WRITE_PREV = false, true)
            for (bool write_prev : {false, true}) {
                ck(cudaMemcpyAsync(d_r_ref, d_r_init, r_elems * sizeof(float), cudaMemcpyDeviceToDevice, st), "cp r ref");
                ck(cudaMemcpyAsync(d_r_got, d_r_init, r_elems * sizeof(float), cudaMemcpyDeviceToDevice, st), "cp r got");
                ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison act_ref");
                ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison act_got");
                ck(cudaMemsetAsync(d_inj_ref, 0xCC, rs_elems * sizeof(float), st), "poison inj_ref");
                ck(cudaMemsetAsync(d_inj_got, 0xDD, rs_elems * sizeof(float), st), "poison inj_got");

                q4_gr_norm_rs_q8_planes(d_r_ref, write_prev ? d_bo_f32 : nullptr, write_prev ? d_pinj : nullptr,
                                        d_wnorm, d_rs_ref, nullptr, d_act_ref, n_embd, hc, rows, eps, st);
                if (!prefill_q8::gemm_q8_0(d_winj, hc, hc_dim, d_act_ref, rows, d_inj_ref, hc,
                                           prefill_q8::Epilogue::Store, st, w_scale)) {
                    fail("test_gr_norm_inject_fuse: gemm_q8_0 ref failed");
                }
                if (!q4_gr_norm_rs_q8_planes_inject(d_r_got, write_prev ? d_bo_f32 : nullptr,
                                                   write_prev ? d_pinj : nullptr, d_wnorm, d_winj, w_scale,
                                                   d_rs_got, d_inj_got, d_act_got, n_embd, hc, rows, eps, st)) {
                    fail("q4_gr_norm_rs_q8_planes_inject returned false");
                }
                ck(cudaStreamSynchronize(st), "sync f32 inject");

                char tag[128];
                std::snprintf(tag, sizeof(tag), "gr_inj_f32 wp=%d rows=%d sc=%.2f",
                              write_prev ? 1 : 0, rows, w_scale);
                verify_f32_bit_exact(d_download(d_r_got, r_elems), d_download(d_r_ref, r_elems), tag);
                verify_f32_bit_exact(d_download(d_rs_got, rs_elems), d_download(d_rs_ref, rs_elems), tag);
                const auto h_act_got = d_download(d_act_got, act_b);
                const auto h_act_ref = d_download(d_act_ref, act_b);
                verify_q8_act_bit_exact(h_act_got, h_act_ref, rows, hc_dim, tag);
                const auto h_inj_got = d_download(d_inj_got, rs_elems);
                const auto h_inj_gpu = d_download(d_inj_ref, rs_elems);
                const auto h_inj_cpu = cpu_q8_0_act_dot_ref(h_act_got, h_winj_q8, w_scale, rows, hc_dim, hc);
                verify_inj_parity(h_inj_got, h_inj_gpu, 1e-4, 1e-5, worst_abs_gpu, worst_rel_gpu, tag);
                verify_inj_parity(h_inj_got, h_inj_cpu, 1e-4, 1e-5, worst_abs_cpu, worst_rel_cpu, tag);
                if (has_edge_rows) {
                    for (int c = 0; c < hc; ++c) {
                        if (h_inj_got[c] != 0.0f) {
                            std::fprintf(stderr, "FAIL %s: zero row 0 out_inj[%d]=%g != 0\n", tag, c, h_inj_got[c]);
                            std::exit(1);
                        }
                    }
                }
            }

            // 13b: BF16 residual (all 4 modes: 0=r_f32_init, 1=BF16 bo, 2=FP32 bo, 3=live r_bf16)
            for (int mode = 0; mode < 4; ++mode) {
                ck(cudaMemcpyAsync(d_r_bf16_ref, h_r_bf16.data(), r_elems * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, st), "H2D bf16 ref");
                ck(cudaMemcpyAsync(d_r_bf16_got, h_r_bf16.data(), r_elems * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, st), "H2D bf16 got");
                ck(cudaMemsetAsync(d_act_ref, 0xA5, act_b, st), "poison bf16 act_ref");
                ck(cudaMemsetAsync(d_act_got, 0x5A, act_b, st), "poison bf16 act_got");
                ck(cudaMemsetAsync(d_inj_ref, 0xCC, rs_elems * sizeof(float), st), "poison bf16 inj_ref");
                ck(cudaMemsetAsync(d_inj_got, 0xDD, rs_elems * sizeof(float), st), "poison bf16 inj_got");

                const float* r_init_p = (mode == 0) ? d_r_init : nullptr;
                const void* bo_p = (mode == 1) ? static_cast<const void*>(d_bo_bf16)
                                 : (mode == 2) ? static_cast<const void*>(d_bo_f32)
                                               : nullptr;
                const bool bo_bf16 = (mode == 1);
                const float* pinj_p = (mode == 1 || mode == 2) ? d_pinj : nullptr;

                q4_gr_norm_rs_q8_planes_bf16(d_r_bf16_ref, r_init_p, bo_p, bo_bf16, pinj_p, d_wnorm,
                                             d_rs_ref, d_act_ref, n_embd, hc, rows, eps, st);
                if (!prefill_q8::gemm_q8_0(d_winj, hc, hc_dim, d_act_ref, rows, d_inj_ref, hc,
                                           prefill_q8::Epilogue::Store, st, w_scale)) {
                    fail("test_gr_norm_inject_fuse: gemm_q8_0 bf16 ref failed");
                }
                if (!q4_gr_norm_rs_q8_planes_bf16_inject(d_r_bf16_got, r_init_p, bo_p, bo_bf16, pinj_p,
                                                        d_wnorm, d_winj, w_scale, d_rs_got, d_inj_got, d_act_got,
                                                        n_embd, hc, rows, eps, st)) {
                    fail("q4_gr_norm_rs_q8_planes_bf16_inject returned false");
                }
                ck(cudaStreamSynchronize(st), "sync bf16 inject");

                char tag[128];
                std::snprintf(tag, sizeof(tag), "gr_inj_bf16 mode=%d rows=%d sc=%.2f", mode, rows, w_scale);
                verify_u16_bit_exact(d_download(d_r_bf16_got, r_elems), d_download(d_r_bf16_ref, r_elems), tag);
                verify_f32_bit_exact(d_download(d_rs_got, rs_elems), d_download(d_rs_ref, rs_elems), tag);
                const auto h_act_got = d_download(d_act_got, act_b);
                const auto h_act_ref = d_download(d_act_ref, act_b);
                verify_q8_act_bit_exact(h_act_got, h_act_ref, rows, hc_dim, tag);
                const auto h_inj_got = d_download(d_inj_got, rs_elems);
                const auto h_inj_gpu = d_download(d_inj_ref, rs_elems);
                const auto h_inj_cpu = cpu_q8_0_act_dot_ref(h_act_got, h_winj_q8, w_scale, rows, hc_dim, hc);
                verify_inj_parity(h_inj_got, h_inj_gpu, 1e-4, 1e-5, worst_abs_gpu, worst_rel_gpu, tag);
                verify_inj_parity(h_inj_got, h_inj_cpu, 1e-4, 1e-5, worst_abs_cpu, worst_rel_cpu, tag);
                if (has_edge_rows) {
                    for (int c = 0; c < hc; ++c) {
                        if (h_inj_got[c] != 0.0f) {
                            std::fprintf(stderr, "FAIL %s: zero row 0 out_inj[%d]=%g != 0\n", tag, c, h_inj_got[c]);
                            std::exit(1);
                        }
                    }
                }
            }
        }

        cudaFree(d_r_init);
        cudaFree(d_r_ref);
        cudaFree(d_r_got);
        cudaFree(d_r_bf16_ref);
        cudaFree(d_r_bf16_got);
        cudaFree(d_bo_f32);
        cudaFree(d_bo_bf16);
        cudaFree(d_pinj);
        cudaFree(d_rs_ref);
        cudaFree(d_rs_got);
        cudaFree(d_inj_ref);
        cudaFree(d_inj_got);
        cudaFree(d_act_ref);
        cudaFree(d_act_got);
    }

    // 13c: Fail-closed invalid / misaligned / wrong geometry checks (must return false without launching)
    {
        constexpr int rows = 32;
        const size_t act_b = prefill_q8::act_bytes(rows, hc_dim) + 32u;
        float* d_r = d_alloc<float>(static_cast<size_t>(rows) * hc_dim + 16u);
        uint16_t* d_r16 = d_alloc<uint16_t>(static_cast<size_t>(rows) * hc_dim + 16u);
        float* d_bo = d_alloc<float>(static_cast<size_t>(rows) * n_embd + 16u);
        float* d_pinj = d_alloc<float>(static_cast<size_t>(rows) * hc + 16u);
        float* d_rs = d_alloc<float>(static_cast<size_t>(rows) * hc + 16u);
        float* d_inj = d_alloc<float>(static_cast<size_t>(rows) * hc + 16u);
        uint8_t* d_act = d_alloc<uint8_t>(act_b);

        auto expect_false = [](bool v, const char* msg) {
            if (v) {
                std::fprintf(stderr, "FAIL fail-closed: %s returned true\n", msg);
                std::exit(1);
            }
        };

        // Bad geometry
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    1024, 4, rows, eps, st), "f32 n_embd=1024");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 2, rows, eps, st), "f32 hc=2");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, 0, eps, st), "f32 rows=0");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 4096, 4, rows, eps, st), "bf16 n_embd=4096");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 8, rows, eps, st), "bf16 hc=8");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, -4, eps, st), "bf16 rows=-4");

        // Null pointers & mutual exclusion
        expect_false(q4_gr_norm_rs_q8_planes_inject(nullptr, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 null r");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, d_bo, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 bo without prev_inject");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, nullptr, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 null w_norm");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, nullptr, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 null w_inject");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, nullptr, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 null rs");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, nullptr, d_act,
                                                    2048, 4, rows, eps, st), "f32 null out_inj");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, nullptr,
                                                    2048, 4, rows, eps, st), "f32 null q8_act");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(nullptr, nullptr, nullptr, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st), "bf16 null r_bf16");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, d_r, d_bo, false, d_pinj, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 r_f32_init and block_out mutually exclusive");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 bo without prev_inject");

        // Misaligned pointers
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r + 1, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 misaligned r");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, d_bo + 1, d_pinj, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 misaligned block_out");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm + 1, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                    2048, 4, rows, eps, st), "f32 misaligned w_norm");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act + 4,
                                                    2048, 4, rows, eps, st), "f32 misaligned q8_act");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm,
                                                    reinterpret_cast<const uint8_t*>(d_winj) + 1, 1.0f, d_rs, d_inj,
                                                    d_act, 2048, 4, rows, eps, st), "f32 odd-byte w_inject");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16 + 1, nullptr, nullptr, false, nullptr, d_wnorm, d_winj,
                                                         1.0f, d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 misaligned r_bf16");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, d_r + 1, nullptr, false, nullptr, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 misaligned r_f32_init");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo + 1, false, d_pinj, d_wnorm, d_winj, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 misaligned block_out");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm,
                                                         reinterpret_cast<const uint8_t*>(d_winj) + 1, 1.0f,
                                                         d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 odd-byte w_inject");

        // Non-4B-aligned rs, out_inj, prev_inject (+2 B)
        float* const d_rs_off2 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_rs) + 2);
        float* const d_inj_off2 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_inj) + 2);
        const float* const d_pinj_off2 = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_pinj) + 2);
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs_off2, d_inj,
                                                    d_act, 2048, 4, rows, eps, st), "f32 +2B rs");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, nullptr, nullptr, d_wnorm, d_winj, 1.0f, d_rs, d_inj_off2,
                                                    d_act, 2048, 4, rows, eps, st), "f32 +2B out_inj");
        expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, d_bo, d_pinj_off2, d_wnorm, d_winj, 1.0f, d_rs, d_inj,
                                                    d_act, 2048, 4, rows, eps, st), "f32 +2B prev_inject");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm, d_winj,
                                                         1.0f, d_rs_off2, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 +2B rs");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, nullptr, false, nullptr, d_wnorm, d_winj,
                                                         1.0f, d_rs, d_inj_off2, d_act, 2048, 4, rows, eps, st),
                     "bf16 +2B out_inj");
        expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo, false, d_pinj_off2, d_wnorm, d_winj,
                                                         1.0f, d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                     "bf16 +2B prev_inject");

        ck(cudaGetLastError(), "fail-closed clean CUDA state");

        // Valid +2 B-aligned w_inject_q8_0 base pointer must match 16B-aligned base pointer bit-identically.
        {
            const size_t r_elems = static_cast<size_t>(rows) * hc_dim;
            const size_t bo_elems = static_cast<size_t>(rows) * n_embd;
            const size_t rs_elems = static_cast<size_t>(rows) * hc;
            const auto h_r_src = make_randn(r_elems, rng, 0.8f);
            std::vector<uint16_t> h_r16_src(r_elems);
            for (size_t i = 0; i < r_elems; ++i) h_r16_src[i] = f32_to_bf16_rne(h_r_src[i]);
            const auto h_bo_src = make_randn(bo_elems, rng, 0.6f);
            const auto h_pinj_src = make_randn(rs_elems, rng, 0.9f);

            const size_t winj_bytes = h_winj_q8.size() * sizeof(BlockQ8_0);
            uint8_t* d_winj_buf = d_alloc<uint8_t>(winj_bytes + 16u);
            ck(cudaMemcpyAsync(d_winj_buf + 2, h_winj_q8.data(), winj_bytes, cudaMemcpyHostToDevice, st), "H2D winj+2");
            ck(cudaMemcpyAsync(d_bo, h_bo_src.data(), bo_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D bo");
            ck(cudaMemcpyAsync(d_pinj, h_pinj_src.data(), rs_elems * sizeof(float), cudaMemcpyHostToDevice, st),
               "H2D pinj");

            float* d_inj_a16 = d_alloc<float>(rs_elems);
            float* d_inj_a2 = d_alloc<float>(rs_elems);
            // FP32 path
            ck(cudaMemcpyAsync(d_r, h_r_src.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D r a16");
            if (!q4_gr_norm_rs_q8_planes_inject(d_r, d_bo, d_pinj, d_wnorm, d_winj, 0.75f, d_rs, d_inj_a16, d_act,
                                                2048, 4, rows, eps, st)) {
                fail("f32 16B-aligned w_inject reference failed");
            }
            ck(cudaMemcpyAsync(d_r, h_r_src.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D r a2");
            if (!q4_gr_norm_rs_q8_planes_inject(d_r, d_bo, d_pinj, d_wnorm, d_winj_buf + 2, 0.75f, d_rs, d_inj_a2, d_act,
                                                2048, 4, rows, eps, st)) {
                fail("f32 +2B-aligned w_inject returned false");
            }
            ck(cudaStreamSynchronize(st), "sync f32 +2B w_inject");
            verify_f32_bit_exact(d_download(d_inj_a2, rs_elems), d_download(d_inj_a16, rs_elems), "f32 +2B w_inject");

            // BF16 path
            ck(cudaMemcpyAsync(d_r16, h_r16_src.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
               "H2D r16 a16");
            if (!q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo, false, d_pinj, d_wnorm, d_winj, 0.75f,
                                                     d_rs, d_inj_a16, d_act, 2048, 4, rows, eps, st)) {
                fail("bf16 16B-aligned w_inject reference failed");
            }
            ck(cudaMemcpyAsync(d_r16, h_r16_src.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
               "H2D r16 a2");
            if (!q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo, false, d_pinj, d_wnorm, d_winj_buf + 2,
                                                     0.75f, d_rs, d_inj_a2, d_act, 2048, 4, rows, eps, st)) {
                fail("bf16 +2B-aligned w_inject returned false");
            }
            ck(cudaStreamSynchronize(st), "sync bf16 +2B w_inject");
            verify_f32_bit_exact(d_download(d_inj_a2, rs_elems), d_download(d_inj_a16, rs_elems), "bf16 +2B w_inject");

            // Sticky-error fail-closed: pre-existing CUDA error must cause immediate false without mutating r/r_bf16
            // and without clearing the sticky error.
            ck(cudaMemcpyAsync(d_r, h_r_src.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice, st), "H2D r guard");
            ck(cudaMemcpyAsync(d_r16, h_r16_src.data(), r_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
               "H2D r16 guard");
            ck(cudaStreamSynchronize(st), "sync guard");

            // Trigger harmless sticky cudaErrorInvalidValue for f32 check.
            (void) cudaMemcpyAsync(nullptr, d_r, 4, cudaMemcpyDeviceToDevice, st);
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                fail("sticky-error setup failed to produce cudaErrorInvalidValue (f32)");
            }
            expect_false(q4_gr_norm_rs_q8_planes_inject(d_r, d_bo, d_pinj, d_wnorm, d_winj, 1.0f, d_rs, d_inj, d_act,
                                                        2048, 4, rows, eps, st), "f32 sticky-error fail-closed");
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                fail("f32 sticky-error was swallowed instead of preserved");
            }
            if (cudaGetLastError() != cudaErrorInvalidValue) {
                fail("f32 sticky-error clear mismatch");
            }
            ck(cudaStreamSynchronize(st), "sync f32 sticky guard");
            verify_f32_bit_exact(d_download(d_r, r_elems), h_r_src, "f32 sticky-error r unchanged");

            // Trigger harmless sticky cudaErrorInvalidValue for bf16 check.
            (void) cudaMemcpyAsync(nullptr, d_r, 4, cudaMemcpyDeviceToDevice, st);
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                fail("sticky-error setup failed to produce cudaErrorInvalidValue (bf16)");
            }
            expect_false(q4_gr_norm_rs_q8_planes_bf16_inject(d_r16, nullptr, d_bo, false, d_pinj, d_wnorm, d_winj,
                                                             1.0f, d_rs, d_inj, d_act, 2048, 4, rows, eps, st),
                         "bf16 sticky-error fail-closed");
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                fail("bf16 sticky-error was swallowed instead of preserved");
            }
            if (cudaGetLastError() != cudaErrorInvalidValue) {
                fail("bf16 sticky-error clear mismatch");
            }
            ck(cudaStreamSynchronize(st), "sync bf16 sticky guard");
            verify_u16_bit_exact(d_download(d_r16, r_elems), h_r16_src, "bf16 sticky-error r_bf16 unchanged");

            cudaFree(d_inj_a16);
            cudaFree(d_inj_a2);
            cudaFree(d_winj_buf);
        }

        cudaFree(d_r);
        cudaFree(d_r16);
        cudaFree(d_bo);
        cudaFree(d_pinj);
        cudaFree(d_rs);
        cudaFree(d_inj);
        cudaFree(d_act);
    }

    cudaFree(d_wnorm);
    cudaFree(d_winj);
    std::printf("[PASS] test_gr_norm_inject_fuse (0-ULP r/r_bf16/rs/q8_act across FP32+BF16 all 6 modes, rows=1..1024, "
                "scale=1/0.75, edge rows, vs gemm_q8_0 worst max_abs=%.2e rel_l2=%.2e, vs CPU worst max_abs=%.2e rel_l2=%.2e, fail-closed)\n",
                worst_abs_gpu, worst_rel_gpu, worst_abs_cpu, worst_rel_cpu);
}

// ============================================================================
// Test 12: DenseTc::mul_f32_tf32 small F32 prefill parity & negative guards
// ============================================================================
void test_mul_f32_tf32(std::mt19937& rng, cudaStream_t st) {
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 32, 32, 128), "ssm_alpha n=128");
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 256, 256, 1024), "ffn_gate_inp n=1024");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 32, 32, 64), "n=64 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 16, 16, 128), "n_out=16 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 512, 512, 128), "n_out=512 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 64, 32, 128), "per != n_out rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(260, 64, 64, 128), "n_in=260 rejected");

    void* blas = blas_create(st);
    if (!blas) fail("test_mul_f32_tf32: blas_create returned nullptr");

    DenseTc dtc(false);
    double worst_max_rel = 0.0;
    double worst_rel_l2 = 0.0;
    double worst_cos = 1.0;

    for (int n_out : {32, 256}) {
        for (int n : {128, 1024}) {
            constexpr int n_in = 2048;
            const auto h_w = make_randn(static_cast<size_t>(n_out) * n_in, rng, 0.05f);
            const auto h_x = make_randn(static_cast<size_t>(n) * n_in, rng, 1.0f);
            const size_t out_elems = static_cast<size_t>(n) * n_out;

            float* d_w = d_upload(h_w);
            float* d_x = d_upload(h_x);
            float* d_ref = d_alloc<float>(out_elems);
            float* d_got = d_alloc<float>(out_elems);

            ck(cudaMemsetAsync(d_ref, 0xA5, out_elems * sizeof(float), st), "poison tf32 ref");
            ck(cudaMemsetAsync(d_got, 0x5A, out_elems * sizeof(float), st), "poison tf32 got");

            gemm_f32(blas, d_w, d_x, d_ref, n_in, n_out, n_out, n);
            if (!dtc.mul_f32_tf32(blas, d_w, d_x, d_got, n_in, n_out, n, st)) {
                fail("DenseTc::mul_f32_tf32 returned false on eligible SM80+ shape");
            }
            if (dtc.has_scratch()) {
                fail("DenseTc::mul_f32_tf32 must allocate zero scratch VRAM");
            }
            ck(cudaStreamSynchronize(st), "sync mul_f32_tf32");

            const auto h_ref = d_download(d_ref, out_elems);
            const auto h_got = d_download(d_got, out_elems);

            double max_abs = 0.0;
            double max_ref = 0.0;
            double err_sq = 0.0;
            double ref_sq = 0.0;
            double got_sq = 0.0;
            double dot = 0.0;
            for (size_t i = 0; i < out_elems; ++i) {
                const double r = static_cast<double>(h_ref[i]);
                const double g = static_cast<double>(h_got[i]);
                if (!std::isfinite(g)) fail("DenseTc::mul_f32_tf32 produced non-finite output");
                max_abs = std::max(max_abs, std::fabs(g - r));
                max_ref = std::max(max_ref, std::fabs(r));
                err_sq += (g - r) * (g - r);
                ref_sq += r * r;
                got_sq += g * g;
                dot += g * r;
            }
            const double max_rel = (max_ref > 0.0) ? (max_abs / max_ref) : max_abs;
            const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
            const double cos_sim = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 0.0;

            worst_max_rel = std::max(worst_max_rel, max_rel);
            worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
            worst_cos = std::min(worst_cos, cos_sim);

            if (max_rel >= 2e-3 || rel_l2 >= 2e-3 || cos_sim <= 0.99999) {
                std::fprintf(stderr,
                             "FAIL mul_f32_tf32 (2048x%d n=%d): max_rel=%.3e rel_l2=%.3e cos_sim=%.8f\n",
                             n_out, n, max_rel, rel_l2, cos_sim);
                std::exit(1);
            }

            cudaFree(d_w);
            cudaFree(d_x);
            cudaFree(d_ref);
            cudaFree(d_got);
        }
    }

    // Negative guard cases must return false cleanly without modifying `y`.
    {
        constexpr size_t kNegElems = 512u * 128u;
        float* d_w = d_alloc<float>(2048u * 512u);
        float* d_x = d_alloc<float>(2048u * 128u);
        float* d_y = d_alloc<float>(kNegElems);
        ck(cudaMemsetAsync(d_y, 0xA5, kNegElems * sizeof(float), st), "poison neg y");
        ck(cudaStreamSynchronize(st), "sync poison neg y");

        cudaStream_t st_other = nullptr;
        ck(cudaStreamCreate(&st_other), "cudaStreamCreate st_other");

        if (dtc.mul_f32_tf32(blas, d_w, d_x, d_y, 2048, 32, 64, st)) fail("neg guard n=64 must return false");
        if (dtc.mul_f32_tf32(blas, d_w, d_x, d_y, 2048, 16, 128, st)) fail("neg guard n_out=16 must return false");
        if (dtc.mul_f32_tf32(blas, d_w, d_x, d_y, 2048, 512, 128, st)) fail("neg guard n_out=512 must return false");
        if (dtc.mul_f32_tf32(blas, d_w, d_x, d_y, 260, 64, 128, st)) fail("neg guard n_in=260 must return false");
        if (dtc.mul_f32_tf32(nullptr, d_w, d_x, d_y, 2048, 32, 128, st)) fail("neg guard blas=null must return false");
        if (dtc.mul_f32_tf32(blas, nullptr, d_x, d_y, 2048, 32, 128, st)) fail("neg guard w=null must return false");
        if (dtc.mul_f32_tf32(blas, d_w, nullptr, d_y, 2048, 32, 128, st)) fail("neg guard x=null must return false");
        if (dtc.mul_f32_tf32(blas, d_w, d_x, nullptr, 2048, 32, 128, st)) fail("neg guard y=null must return false");
        if (dtc.mul_f32_tf32(blas, d_w, d_x, d_y, 2048, 32, 128, st_other))
            fail("neg guard mismatched stream must return false");

        ck(cudaStreamSynchronize(st), "sync neg checks");
        const auto h_bytes = d_download(reinterpret_cast<const uint8_t*>(d_y), kNegElems * sizeof(float));
        for (size_t i = 0; i < h_bytes.size(); ++i) {
            if (h_bytes[i] != 0xA5u) fail("DenseTc::mul_f32_tf32 negative guard modified y");
        }

        ck(cudaStreamDestroy(st_other), "cudaStreamDestroy st_other");
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
    }

    blas_destroy(blas);
    std::printf("[PASS] test_mul_f32_tf32 (max_rel=%.3e rel_l2=%.3e cos_sim=%.8f, zero scratch, neg guards ok)\n",
                worst_max_rel, worst_rel_l2, worst_cos);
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
    test_gr_bf16_kernels(rng, st);
    test_dense_tc_bf16_prefill(rng, st);
    test_gdn_prompt_bf16(rng, st);
    test_qsa_bf16_consumers(rng, st);
    test_gr_norm_inject_fuse(rng, st);
    test_mul_f32_tf32(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASS\n");
    return 0;
}
