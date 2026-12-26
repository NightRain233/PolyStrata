// src/poly/moe_iq3s_tc_test.cu - Standalone GPU unit test for moe_iq3s_tc::run() (exit 77 if no SM80+ GPU).
//
// Verifies:
//   - Strict 0-ULP memcmp parity against gemm_iq_i8_grouped + swiglu_clamp_i8_rows + gemm_iq_i8_grouped
//     on shuffled non-contiguous slot_at offsets, partial rc < rg, empty cnt==0 experts,
//     cn in {1, 7, 8, 16, 31, 32, 33, 63, 64, 65, 127, 128, 195}, non-identity tok_ids & place_ids,
//     limit=7.0f and +inf, all-zero activation row (amax==0), and non-Qwen4 shape (512 x 256).
//   - Fail-closed negative checks for flag off, type != 21, misaligned slot0, insufficient scratch,
//     n_embd % 256 != 0, n_cached == 0, rc == 0, gu_bytes mismatch.
//   - Repeated replay + CUDA Graph capture/replay idempotency (byte-identical).
//   - Optional --bench: E=256, n_tok=1024 Zipf comparison vs gemm_iq_i8_grouped + swiglu_clamp_i8_rows.
#include "cuda_hw_topo.hpp"
#include "moe_iq3s_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/poly/kernels.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
namespace strata::poly {
// Defined in src/poly/kernels.cu (declared in engine.hpp, which standalone .cu tests do not include).
void moe_gather_add(const float* dx, const int32_t* tok_ids, const int32_t* tok_off,
                    const int32_t* row_idx, const float* row_w, float* acc,
                    int n_embd, int n_tok, int n_rows, int acc_rows, void* stream);
}  // namespace strata::poly
#endif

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

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t err__ = (x);                                                                   \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

namespace k = strata::kernels;
namespace p = strata::poly;
namespace tc = strata::poly::moe_iq3s_tc;

constexpr int kTypeIq3s = 21;
constexpr size_t kIq3sBlkBytes = 110;

struct __align__(2) TestIq3sBlk {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(TestIq3sBlk) == kIq3sBlkBytes, "TestIq3sBlk size");

uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

void fill_iq3s(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_real_distribution<float> dd(0.002f, 0.04f);
    for (size_t i = 0; i < n_blk; ++i) {
        TestIq3sBlk b;
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        for (int j = 0; j < 64; ++j) b.qs[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 8; ++j) b.qh[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 32; ++j) b.signs[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 4; ++j) b.scales[j] = static_cast<uint8_t>(bd(rng));
        std::memcpy(dst + i * kIq3sBlkBytes, &b, kIq3sBlkBytes);
    }
}

void fill_xq(std::vector<uint8_t>& xq, int64_t rows, int K, std::mt19937& rng, int zero_row = -1) {
    const int nb = K / 32;
    xq.assign(static_cast<size_t>(rows) * (static_cast<size_t>(K) + static_cast<size_t>(nb) * 8u), 0);
    int8_t* q = reinterpret_cast<int8_t*>(xq.data());
    float* d = reinterpret_cast<float*>(xq.data() + static_cast<size_t>(rows) * static_cast<size_t>(K));
    float* ds = d + static_cast<size_t>(rows) * static_cast<size_t>(nb);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.04f);
    for (int64_t r = 0; r < rows; ++r) {
        if (r == zero_row) continue;
        for (int b = 0; b < nb; ++b) {
            const float sc = sd(rng);
            int sum = 0;
            for (int l = 0; l < 32; ++l) {
                const int8_t v = static_cast<int8_t>(qd(rng));
                q[static_cast<size_t>(r) * K + b * 32 + l] = v;
                sum += v;
            }
            d[static_cast<size_t>(r) * nb + b] = sc;
            ds[static_cast<size_t>(r) * nb + b] = sc * static_cast<float>(sum);
        }
    }
}

void run_ref_by_class(const uint8_t* d_slot0, const int64_t* d_slot_at, const std::vector<int32_t>& bounds,
                      const int32_t* d_bounds, const int32_t* d_tok, const int32_t* d_place,
                      const void* d_xq, int64_t q_rows, void* d_hq, float* d_gu, float* d_out,
                      size_t gu_bytes, size_t d_bytes, int n_cached, int rc, int n_embd, int n_ff,
                      float limit, cudaStream_t s) {
    auto tcls = [](int r) { return r <= 32 ? 0 : (r <= 128 ? 1 : 2); };
    const size_t gu2 = 2u * gu_bytes;
    const size_t mat_bytes_ignored = gu2 + d_bytes;
    for (int g0 = 0; g0 < n_cached;) {
        const int r0 = bounds[g0 + 1] - bounds[g0];
        const int c = tcls(r0);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1) {
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        }
        if (most > 0) {
            const bool ok = k::gemm_iq_i8_grouped(
                kTypeIq3s, d_slot0, mat_bytes_ignored, 2 * n_ff, n_embd, d_xq, q_rows,
                d_bounds + g0, g1 - g0, most, nullptr, d_gu, 2 * n_ff, s, d_tok, d_slot_at + g0);
            if (!ok) {
                std::fprintf(stderr, "FAIL: ref gemm_iq_i8_grouped(GU) returned false\n");
                std::exit(1);
            }
        }
        g0 = g1;
    }
    p::swiglu_clamp_i8_rows(d_gu, d_hq, n_ff, rc, limit, s, nullptr);
    for (int g0 = 0; g0 < n_cached;) {
        const int r0 = bounds[g0 + 1] - bounds[g0];
        const int c = tcls(r0);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1) {
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        }
        if (most > 0) {
            const bool ok = k::gemm_iq_i8_grouped(
                kTypeIq3s, d_slot0 + gu2, mat_bytes_ignored, n_embd, n_ff, d_hq, rc,
                d_bounds + g0, g1 - g0, most, d_place, d_out, n_embd, s, nullptr, d_slot_at + g0);
            if (!ok) {
                std::fprintf(stderr, "FAIL: ref gemm_iq_i8_grouped(DN) returned false\n");
                std::exit(1);
            }
        }
        g0 = g1;
    }
}

void test_parity_shape(int n_embd, int n_ff, float limit, const char* label,
                       const std::vector<int>& cn_cases_in = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0}) {
    // cn cases covering empty, partial, boundary, multi-tile, and >128 experts.
    const std::vector<int> cn_cases = cn_cases_in;
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int rg = rc + 37;  // simulate extra staged rows beyond rc
    const int64_t q_rows = 256;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kIq3sBlkBytes;
    // Intentionally use a non-256B-aligned, 16B-aligned slot stride to test odd 16B offsets.
    size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;  // extra gaps for non-contiguous shuffled slot_at

    std::mt19937 rng(20261225u + static_cast<uint32_t>(n_embd) + static_cast<uint32_t>(std::isfinite(limit)));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_iq3s(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes + d_bytes) / kIq3sBlkBytes, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);

    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rg), place_ids(rg);
    for (int i = 0; i < rg; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);  // entry 0 -> all-zero token 0 (amax==0)
    std::iota(place_ids.begin(), place_ids.end(), 0);
    std::shuffle(place_ids.begin(), place_ids.end(), rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rg) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rg) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    float *d_gu = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMalloc(&d_out_ref, out_bytes));
    CK(cudaMalloc(&d_out_got, out_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));
    CK(cudaMemset(d_out_ref, 0, out_bytes));
    CK(cudaMemset(d_out_got, 0, out_bytes));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_by_class(d_slots, d_slot_at, bounds, d_bounds, d_tok, d_place,
                     d_xq, q_rows, d_hq_ref, d_gu, d_out_ref,
                     gu_bytes, d_bytes, n_cached, rc, n_embd, n_ff, limit, stream);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.place_ids = d_place;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.out = d_out_got;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 2u * gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = kTypeIq3s;
    args.u_type = kTypeIq3s;
    args.d_type = kTypeIq3s;
    args.clamp_limit = limit;

    if (!tc::run(args, stream)) {
        std::fprintf(stderr, "FAIL [%s]: tc::run returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    std::vector<float> out_ref(out_bytes / sizeof(float)), out_got(out_bytes / sizeof(float));
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_ref.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));

    const size_t q_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_ff);
    const size_t d_off = q_bytes;
    const size_t ds_off = q_bytes + static_cast<size_t>(rc) * static_cast<size_t>(n_ff / 32) * sizeof(float);
    const int q_cmp = std::memcmp(hq_ref.data(), hq_got.data(), q_bytes);
    const int d_cmp = std::memcmp(hq_ref.data() + d_off, hq_got.data() + d_off, ds_off - d_off);
    const int ds_cmp = std::memcmp(hq_ref.data() + ds_off, hq_got.data() + ds_off, hq_bytes - ds_off);
    const int out_cmp = std::memcmp(out_ref.data(), out_got.data(), out_bytes);

    int nan_cnt = 0;
    for (float v : out_got) {
        if (!std::isfinite(v)) ++nan_cnt;
    }
    if (q_cmp != 0 || d_cmp != 0 || ds_cmp != 0 || out_cmp != 0 || nan_cnt != 0) {
        int q8_diff = 0;
        for (size_t i = 0; i < q_bytes; ++i) {
            if (hq_ref[i] != hq_got[i]) ++q8_diff;
        }
        float max_abs = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(out_ref[i] - out_got[i]));
        }
        std::fprintf(stderr, "FAIL [%s]: q_cmp=%d (diff=%d) d_cmp=%d ds_cmp=%d out_cmp=%d max_abs=%.3e nan=%d\n",
                     label, q_cmp, q8_diff, d_cmp, ds_cmp, out_cmp, max_abs, nan_cnt);
        std::exit(1);
    }

    // Repeated replay + CUDA Graph capture/replay idempotency check.
    CK(cudaMemsetAsync(d_hq_got, 0x33, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out_got, 0, out_bytes, stream));
    if (!tc::run(args, stream)) {
        std::fprintf(stderr, "FAIL [%s]: replay tc::run returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0 ||
        std::memcmp(out_ref.data(), out_got.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL [%s]: repeated replay mismatch\n", label);
        std::exit(1);
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (!tc::run(args, stream)) {
        std::fprintf(stderr, "FAIL [%s]: graph capture tc::run returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaMemsetAsync(d_hq_got, 0x77, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out_got, 0, out_bytes, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0 ||
        std::memcmp(out_ref.data(), out_got.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL [%s]: CUDA Graph replay mismatch\n", label);
        std::exit(1);
    }

    // Mutate device-side bounds, slot_at, tok_ids, place_ids between CUDA Graph replays (same rc).
    std::vector<int> cn_mut(cn_cases.rbegin(), cn_cases.rend());
    std::vector<int32_t> bounds_mut(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds_mut[g + 1] = bounds_mut[g] + cn_mut[g];
    std::vector<int64_t> slot_at_mut = slot_at;
    std::rotate(slot_at_mut.begin(), slot_at_mut.begin() + 1, slot_at_mut.end());
    std::vector<int32_t> tok_mut = tok_ids;
    for (int i = 0; i < rc; ++i) tok_mut[i] = static_cast<int32_t>((tok_mut[i] + 37) % q_rows);
    std::vector<int32_t> place_mut = place_ids;
    std::reverse(place_mut.begin(), place_mut.begin() + rc);

    CK(cudaMemcpyAsync(d_bounds, bounds_mut.data(), bounds_mut.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_slot_at, slot_at_mut.data(), slot_at_mut.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_tok, tok_mut.data(), tok_mut.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_place, place_mut.data(), place_mut.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemsetAsync(d_hq_ref, 0xA5, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out_ref, 0, out_bytes, stream));
    run_ref_by_class(d_slots, d_slot_at, bounds_mut, d_bounds, d_tok, d_place,
                     d_xq, q_rows, d_hq_ref, d_gu, d_out_ref,
                     gu_bytes, d_bytes, n_cached, rc, n_embd, n_ff, limit, stream);
    CK(cudaMemsetAsync(d_hq_got, 0x99, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out_got, 0, out_bytes, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_ref.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0 ||
        std::memcmp(out_ref.data(), out_got.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL [%s]: mutated CUDA Graph replay mismatch\n", label);
        std::exit(1);
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));

    std::printf("[PASS] %-24s (n_embd=%d n_ff=%d n_cached=%d lim=%.1f) 0-ULP hq/hd/hds/out + replay + mutated graph\n",
                label, n_embd, n_ff, n_cached, static_cast<double>(limit));

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_parity_independent_gu(int n_embd, int n_ff, float limit, const char* label) {
    const std::vector<int> cn_cases = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int rg = rc + 19;
    const int64_t q_rows = 256;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kIq3sBlkBytes;
    size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 3;

    std::mt19937 rng(20261226u + static_cast<uint32_t>(n_embd));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_iq3s(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes) / kIq3sBlkBytes, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);
    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rg);
    for (int i = 0; i < rg; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rg) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float* d_gu = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    auto tcls = [](int r) { return r <= 32 ? 0 : (r <= 128 ? 1 : 2); };
    for (int g0 = 0; g0 < n_cached;) {
        const int c = tcls(bounds[g0 + 1] - bounds[g0]);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1) {
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        }
        if (most > 0) {
            if (!k::gemm_iq_i8_grouped(kTypeIq3s, d_slots, slot_stride, 2 * n_ff, n_embd, d_xq, q_rows,
                                       d_bounds + g0, g1 - g0, most, nullptr, d_gu, 2 * n_ff, stream, d_tok,
                                       d_slot_at + g0)) {
                std::fprintf(stderr, "FAIL [%s]: ref gemm_iq_i8_grouped(GU) returned false\n", label);
                std::exit(1);
            }
        }
        g0 = g1;
    }
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.place_ids = nullptr;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.out = nullptr;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = 0;
    args.down_off = 18;  // ignored by run_gu
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = kTypeIq3s;
    args.u_type = kTypeIq3s;
    args.d_type = 18;  // non-IQ3_S down type must still allow run_gu
    args.clamp_limit = limit;

    if (!tc::run_gu(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [%s]: tc::run_gu returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));

    const size_t q_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_ff);
    const size_t d_off = q_bytes;
    const size_t ds_off = q_bytes + static_cast<size_t>(rc) * static_cast<size_t>(n_ff / 32) * sizeof(float);
    const int q_cmp = std::memcmp(hq_ref.data(), hq_got.data(), q_bytes);
    const int d_cmp = std::memcmp(hq_ref.data() + d_off, hq_got.data() + d_off, ds_off - d_off);
    const int ds_cmp = std::memcmp(hq_ref.data() + ds_off, hq_got.data() + ds_off, hq_bytes - ds_off);
    if (q_cmp != 0 || d_cmp != 0 || ds_cmp != 0) {
        std::fprintf(stderr, "FAIL [%s]: q_cmp=%d d_cmp=%d ds_cmp=%d\n", label, q_cmp, d_cmp, ds_cmp);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] %-24s (n_embd=%d n_ff=%d dt=18) 0-ULP independent run_gu hq/hd/hds\n",
                label, n_embd, n_ff);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_parity_independent_dn(int n_embd, int n_ff, const char* label) {
    const std::vector<int> cn_cases = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int rg = rc + 23;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kIq3sBlkBytes;
    // Arbitrary non-2*gu_bytes 16B-aligned down offset simulating mixed/asymmetric gate+up sizes.
    const size_t down_off = gu_bytes + 16u;
    size_t slot_stride = ((down_off + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 3;

    std::mt19937 rng(20261227u + static_cast<uint32_t>(n_embd) + static_cast<uint32_t>(n_ff));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) {
        fill_iq3s(h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off, d_bytes / kIq3sBlkBytes, rng);
    }

    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng, /*zero_row=*/0);
    std::vector<int32_t> place_ids(rg);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    std::shuffle(place_ids.begin(), place_ids.end(), rng);

    const size_t out_bytes = static_cast<size_t>(rg) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_place = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out_ref, out_bytes));
    CK(cudaMalloc(&d_out_got, out_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0, out_bytes));
    CK(cudaMemset(d_out_got, 0, out_bytes));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    auto tcls = [](int r) { return r <= 32 ? 0 : (r <= 128 ? 1 : 2); };
    for (int g0 = 0; g0 < n_cached;) {
        const int c = tcls(bounds[g0 + 1] - bounds[g0]);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1) {
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        }
        if (most > 0) {
            if (!k::gemm_iq_i8_grouped(kTypeIq3s, d_slots + down_off, slot_stride, n_embd, n_ff, d_hq, rc,
                                       d_bounds + g0, g1 - g0, most, d_place, d_out_ref, n_embd, stream, nullptr,
                                       d_slot_at + g0)) {
                std::fprintf(stderr, "FAIL [%s]: ref gemm_iq_i8_grouped(DN) returned false\n", label);
                std::exit(1);
            }
        }
        g0 = g1;
    }
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = nullptr;
    args.place_ids = d_place;
    args.xq = nullptr;
    args.hq = d_hq;
    args.out = d_out_got;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = 123;      // asymmetric/ignored by run_dn
    args.d_bytes = d_bytes;
    args.down_off = down_off; // gu_bytes + 16 (!= 2 * gu_bytes)
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = 0;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = 18;        // non-IQ3_S gate/up must still allow run_dn
    args.u_type = 16;
    args.d_type = kTypeIq3s;

    if (!tc::run_dn(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [%s]: tc::run_dn returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<float> out_ref(out_bytes / sizeof(float)), out_got(out_bytes / sizeof(float));
    CK(cudaMemcpy(out_ref.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));

    int nan_cnt = 0;
    for (float v : out_got) {
        if (!std::isfinite(v)) ++nan_cnt;
    }
    if (std::memcmp(out_ref.data(), out_got.data(), out_bytes) != 0 || nan_cnt != 0) {
        float max_abs = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(out_ref[i] - out_got[i]));
        }
        std::fprintf(stderr, "FAIL [%s]: out mismatch max_abs=%.3e nan=%d\n", label, max_abs, nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] %-24s (n_embd=%d n_ff=%d gt=18 down_off=gu+16) 0-ULP independent run_dn out\n",
                label, n_embd, n_ff);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_place));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnv() {
        if (had) test_set_env(name.c_str(), prev.c_str());
        else test_set_env(name.c_str(), nullptr);
    }
};

void test_enabled_precedence() {
    auto assert_en = [](const char* label, bool want) {
        if (tc::enabled() != want) {
            std::fprintf(stderr, "FAIL [enabled_precedence:%s]: got %d, want %d\n",
                         label, tc::enabled() ? 1 : 0, want ? 1 : 0);
            std::exit(1);
        }
    };

    ScopedEnv guard("STRATA_POLY_CUDA_MOE_IQ3S_TC");
    tc::set_override(-1);
    strata::poly::cuda_detail::reset_active_cuda_tier_defaults();

    // Baseline tier (cuda_moe_iq3s_tc = false): unset / empty / falsy env -> false; 1/true/on -> true.
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", nullptr);
    assert_en("baseline_unset", false);
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", "");
    assert_en("baseline_empty", false);
    for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "yes", "YES"}) {
        test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", off_v);
        assert_en(off_v, false);
    }
    for (const char* on_v : {"1", "true", "TRUE", "on", "ON"}) {
        test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", on_v);
        assert_en(on_v, true);
    }

    // Active tier default ON (cuda_moe_iq3s_tc = true): unset / empty -> true; explicit falsy env rolls back.
    strata::poly::cuda_detail::CudaTierDefaults d_on{};
    d_on.cuda_moe_iq3s_tc = true;
    strata::poly::cuda_detail::set_active_cuda_tier_defaults(d_on);
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", nullptr);
    assert_en("tier_on_unset", true);
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", "");
    assert_en("tier_on_empty", true);
    for (const char* off_v : {"0", "off", "false", "yes"}) {
        test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", off_v);
        assert_en(off_v, false);
    }
    for (const char* on_v : {"1", "true", "on"}) {
        test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", on_v);
        assert_en(on_v, true);
    }

    // Explicit test override takes highest precedence over both env and tier.
    tc::set_override(0);
    assert_en("override_0_over_env1", false);
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", "0");
    tc::set_override(1);
    assert_en("override_1_over_env0", true);

    tc::set_override(-1);
    strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
    test_set_env("STRATA_POLY_CUDA_MOE_IQ3S_TC", nullptr);
    assert_en("restored_baseline", false);
    std::printf("[PASS] enabled_precedence       (tier default ON/OFF + live env + override)\n");
}

void test_negative_guards() {
    uint8_t dummy_buf[256] = {};
    int64_t dummy_at[2] = {};
    int32_t dummy_i32[4] = {};
    float dummy_f32[4] = {};
    auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(dummy_buf) + 15u) & ~uintptr_t(15u));

    auto make_valid = [&]() {
        tc::Args a{};
        a.slot0 = aligned;
        a.slot_at = dummy_at;
        a.bounds = dummy_i32;
        a.tok_ids = dummy_i32;
        a.place_ids = dummy_i32;
        a.xq = aligned;
        a.hq = aligned;
        a.out = dummy_f32;
        a.scratch = aligned;
        a.n_embd = 2048;
        a.n_ff = 512;
        a.gu_bytes = static_cast<size_t>(512) * 8u * kIq3sBlkBytes;
        a.d_bytes = static_cast<size_t>(2048) * 2u * kIq3sBlkBytes;
        a.down_off = 2u * a.gu_bytes;
        a.n_cached = 4;
        a.rc = 128;
        a.q_rows = 16;
        a.gu_type = kTypeIq3s;
        a.u_type = kTypeIq3s;
        a.d_type = kTypeIq3s;
        a.clamp_limit = 7.0f;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        return a;
    };

    int n_checks = 0;
    auto assert_reject = [&](const char* name, tc::Args a) {
        ++n_checks;
        if (tc::run(a, nullptr)) {
            std::fprintf(stderr, "FAIL [neg:%s]: expected run() false\n", name);
            std::exit(1);
        }
    };
    auto assert_reject_gu = [&](const char* name, tc::Args a) {
        ++n_checks;
        if (tc::run_gu(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_gu:%s]: expected run_gu() false\n", name);
            std::exit(1);
        }
    };
    auto assert_reject_dn = [&](const char* name, tc::Args a) {
        ++n_checks;
        if (tc::run_dn(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_dn:%s]: expected run_dn() false\n", name);
            std::exit(1);
        }
    };

    tc::set_override(0);
    assert_reject("flag_off", make_valid());
    assert_reject_gu("flag_off", make_valid());
    assert_reject_dn("flag_off", make_valid());

    tc::set_override(1);
    { auto a = make_valid(); a.gu_type = 12; assert_reject("gt!=21", a); assert_reject_gu("gt!=21", a); }
    { auto a = make_valid(); a.u_type = 18; assert_reject("ut!=21", a); assert_reject_gu("ut!=21", a); }
    { auto a = make_valid(); a.d_type = 20; assert_reject("dt!=21", a); assert_reject_dn("dt!=21", a); }
    { auto a = make_valid(); a.down_off += 8; assert_reject("misaligned_down_off", a); assert_reject_dn("misaligned_down_off", a); }
    { auto a = make_valid(); a.slot0 = aligned + 2; assert_reject("misaligned_slot0", a); }
    { auto a = make_valid(); a.xq = aligned + 4; assert_reject("misaligned_xq", a); }
    { auto a = make_valid(); a.hq = aligned + 4; assert_reject("misaligned_hq", a); }
    { auto a = make_valid(); a.scratch = aligned + 2; assert_reject("misaligned_scratch", a); }
    { auto a = make_valid(); a.q_rows = 0; assert_reject("q_rows==0", a); }
    { auto a = make_valid(); a.scratch_bytes -= 1; assert_reject("short_scratch", a); }
    { auto a = make_valid(); a.n_embd = 2048 + 32; assert_reject("embd_mod256", a); }
    { auto a = make_valid(); a.n_ff = 512 + 64; assert_reject("ff_mod256", a); }
    { auto a = make_valid(); a.n_cached = 0; assert_reject("n_cached==0", a); }
    { auto a = make_valid(); a.rc = 0; assert_reject("rc==0", a); }
    { auto a = make_valid(); a.gu_bytes += 110; assert_reject("gu_bytes_mismatch", a); }
    { auto a = make_valid(); a.d_bytes += 110; assert_reject("d_bytes_mismatch", a); }
    // Verify run() stays atomic/fail-closed when only GU fails or only DN fails.
    { auto a = make_valid(); a.gu_type = 18; a.u_type = 18; a.gu_bytes = 123; a.down_off = 512 + 16; assert_reject("run_atomic_mixed_gu", a); }
    { auto a = make_valid(); a.d_type = 18; assert_reject("run_atomic_mixed_dn", a); }
    // Independent GU rejects gu_type!=21; independent DN rejects d_type!=21 (acceptance of mixed partners proven in parity tests).
    { auto a = make_valid(); a.gu_type = 18; a.d_type = 18; assert_reject_gu("gu_rejects_gt18_even_dt18", a); }
    { auto a = make_valid(); a.d_type = 18; a.gu_type = 18; a.gu_bytes = 123; a.down_off = 512 + 16; assert_reject_dn("dn_rejects_dt18_even_gt18", a); }

    auto assert_reject_scatter = [&](const char* name, tc::Args a) {
        ++n_checks;
        if (tc::run_dn_scatter(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_scatter:%s]: expected run_dn_scatter() false\n", name);
            std::exit(1);
        }
    };
    auto assert_scatter_ok = [&](const char* name, tc::Args a, bool want) {
        ++n_checks;
        if (tc::dn_scatter_ok(a) != want) {
            std::fprintf(stderr, "FAIL [neg_scatter_ok:%s]: expected dn_scatter_ok() %s\n", name,
                         want ? "true" : "false");
            std::exit(1);
        }
    };
    auto make_valid_scatter = [&]() {
        tc::Args a = make_valid();
        a.row_w = dummy_f32;
        a.acc_rows = 16;
        return a;
    };
    tc::set_override(0);
    assert_reject_scatter("flag_off", make_valid_scatter());
    assert_scatter_ok("flag_off", make_valid_scatter(), false);

    tc::set_override(1);
    assert_scatter_ok("valid", make_valid_scatter(), true);
    { auto a = make_valid_scatter(); a.row_w = nullptr; assert_reject_scatter("null_row_w", a); assert_scatter_ok("null_row_w", a, false); }
    { auto a = make_valid_scatter(); a.acc_rows = 0; assert_reject_scatter("acc_rows==0", a); assert_scatter_ok("acc_rows==0", a, false); }
    { auto a = make_valid_scatter(); a.acc_rows = -1; assert_reject_scatter("acc_rows<0", a); assert_scatter_ok("acc_rows<0", a, false); }
    { auto a = make_valid_scatter(); a.tok_ids = nullptr; assert_reject_scatter("null_tok_ids", a); assert_scatter_ok("null_tok_ids", a, false); }
    {
        auto a = make_valid_scatter();
        a.out = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dummy_f32) + 2u);
        assert_reject_scatter("misaligned_out", a);
        assert_scatter_ok("misaligned_out", a, false);
    }
    { auto a = make_valid_scatter(); a.down_off += 8; assert_reject_scatter("misaligned_down_off", a); assert_scatter_ok("misaligned_down_off", a, false); }
    { auto a = make_valid_scatter(); a.d_type = 18; assert_reject_scatter("dt!=21", a); assert_scatter_ok("dt!=21", a, false); }
    { auto a = make_valid_scatter(); a.d_bytes += 110; assert_reject_scatter("d_bytes_mismatch", a); assert_scatter_ok("d_bytes_mismatch", a, false); }
    { auto a = make_valid_scatter(); a.hq = aligned + 4; assert_reject_scatter("misaligned_hq", a); assert_scatter_ok("misaligned_hq", a, false); }
    { auto a = make_valid_scatter(); a.slot0 = aligned + 2; assert_reject_scatter("misaligned_slot0", a); assert_scatter_ok("misaligned_slot0", a, false); }
    { auto a = make_valid_scatter(); a.scratch = aligned + 2; assert_reject_scatter("misaligned_scratch", a); assert_scatter_ok("misaligned_scratch", a, false); }
    { auto a = make_valid_scatter(); a.scratch_bytes -= 1; assert_reject_scatter("short_scratch", a); assert_scatter_ok("short_scratch", a, false); }
    {
        auto a = make_valid_scatter();
        a.n_cached = 65536;
        a.rc = 64;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        assert_reject_scatter("max_groups_gt_65535", a);
        assert_scatter_ok("max_groups_gt_65535", a, false);
    }
    { auto a = make_valid_scatter(); a.n_embd = 2048 + 32; assert_reject_scatter("embd_mod256", a); assert_scatter_ok("embd_mod256", a, false); }
    { auto a = make_valid_scatter(); a.n_ff = 512 + 64; assert_reject_scatter("ff_mod256", a); assert_scatter_ok("ff_mod256", a, false); }
    // Independent DN scatter ignores gu_type/u_type/gu_bytes and place_ids.
    {
        auto a = make_valid_scatter();
        a.gu_type = 18;
        a.u_type = 16;
        a.gu_bytes = 123;
        a.place_ids = nullptr;
        assert_scatter_ok("indep_of_gu_and_place_ids", a, true);
    }
    tc::set_override(-1);

    std::printf("[PASS] negative fail-closed guards (%d/%d)\n", n_checks, n_checks);
}

void test_dn_scatter_case(int n_embd, int n_ff, const std::vector<int>& cn_cases, bool sparse_aux, const char* label) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int acc_rows = 32;
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kIq3sBlkBytes;
    // Sparse staged mode uses down_off=0 and odd 16B-aligned stride (matching gu_step=2*gu+16 pattern).
    const size_t down_off = sparse_aux ? 0u : (2u * gu_bytes);
    size_t slot_stride = sparse_aux ? (std::max(d_bytes, 2u * gu_bytes) + 16u) : (2u * gu_bytes + d_bytes);
    slot_stride = (slot_stride + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = sparse_aux ? (n_cached * 2 + 5) : (n_cached + 4);

    std::mt19937 rng(20261228u + static_cast<uint32_t>(n_embd) + static_cast<uint32_t>(n_ff) +
                     static_cast<uint32_t>(sparse_aux ? 99 : 0) + static_cast<uint32_t>(n_cached));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) {
        const int aux_idx = sparse_aux ? perm[g * 2] : perm[g];
        slot_at[g] = static_cast<int64_t>(aux_idx) * static_cast<int64_t>(slot_stride);
    }

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) {
        fill_iq3s(h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off, d_bytes / kIq3sBlkBytes, rng);
    }

    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng, /*zero_row=*/0);

    // Force multiple distinct experts to collide on the same dst_tok, plus zero, negative, and out-of-range tokens.
    std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    std::vector<int32_t> tok_ids(rc), place_ids(rc);
    std::vector<float> row_w(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    int hot_tok_hits = 0;
    for (int i = 0; i < rc; ++i) {
        if (i % 5 == 0) {
            tok_ids[i] = 3;  // hot token hit by many distinct experts
            ++hot_tok_hits;
        } else {
            tok_ids[i] = td(rng);
        }
        if (i == 0) row_w[i] = 0.0f;
        else if (i == 1) row_w[i] = -0.75f;
        else if (i == 2) row_w[i] = 1.25f;
        else row_w[i] = wd(rng);
    }
    if (rc >= 10) {
        tok_ids[rc - 2] = -1;        // must be safely skipped
        tok_ids[rc - 1] = acc_rows;  // must be safely skipped
    }

    // Build CSR reference inputs skipping out-of-range tok_ids.
    std::vector<std::vector<int>> tok_rows(acc_rows);
    for (int i = 0; i < rc; ++i) {
        if (tok_ids[i] >= 0 && tok_ids[i] < acc_rows) tok_rows[tok_ids[i]].push_back(i);
    }
    std::vector<int32_t> csr_tok_ids, csr_tok_off, csr_row_idx;
    std::vector<float> csr_row_w;
    int off = 0;
    for (int t = 0; t < acc_rows; ++t) {
        if (tok_rows[t].empty()) continue;
        csr_tok_ids.push_back(t);
        csr_tok_off.push_back(off);
        for (int r : tok_rows[t]) {
            csr_row_idx.push_back(r);
            csr_row_w.push_back(row_w[r]);
            ++off;
        }
    }
    csr_tok_off.push_back(off);

    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);

    std::uniform_real_distribution<float> init_d(-0.5f, 0.5f);
    std::vector<float> h_init(out_elems + 2 * kGuard, kSentinel);
    for (size_t i = 0; i < out_elems; ++i) h_init[kGuard + i] = init_d(rng);

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
    float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_dx = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_csr_tids, std::max<size_t>(1, csr_tok_ids.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_toff, csr_tok_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_ridx, std::max<size_t>(1, csr_row_idx.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_rw, std::max<size_t>(1, csr_row_w.size()) * sizeof(float)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_dx, dx_bytes));
    CK(cudaMalloc(&d_out_ref, h_init.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_got, h_init.size() * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!csr_tok_ids.empty()) {
        CK(cudaMemcpy(d_csr_tids, csr_tok_ids.data(), csr_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_ridx, csr_row_idx.data(), csr_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_rw, csr_row_w.data(), csr_row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_csr_toff, csr_tok_off.data(), csr_tok_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);

    tc::Args ref_args{};
    ref_args.slot0 = d_slots;
    ref_args.slot_at = d_slot_at;
    ref_args.bounds = d_bounds;
    ref_args.place_ids = d_place;
    ref_args.hq = d_hq;
    ref_args.out = d_dx;
    ref_args.scratch = d_scratch;
    ref_args.scratch_bytes = scratch_bytes;
    ref_args.d_bytes = d_bytes;
    ref_args.down_off = down_off;
    ref_args.n_cached = n_cached;
    ref_args.rc = rc;
    ref_args.n_embd = n_embd;
    ref_args.n_ff = n_ff;
    ref_args.d_type = kTypeIq3s;
    if (!tc::run_dn(ref_args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [scatter:%s]: ref run_dn failed\n", label);
        std::exit(1);
    }
    p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_out_ref + kGuard,
                      n_embd, static_cast<int>(csr_tok_ids.size()), rc, acc_rows, stream);

    tc::Args sc_args = ref_args;
    sc_args.place_ids = nullptr;
    sc_args.tok_ids = d_tok;
    sc_args.row_w = d_row_w;
    sc_args.acc_rows = acc_rows;
    sc_args.out = d_out_got + kGuard;
    // Also exercise plan_groups=false reusing the GroupDesc left in d_scratch by ref_args.
    if (!tc::run_dn_scatter(sc_args, stream, /*plan_groups=*/false)) {
        std::fprintf(stderr, "FAIL [scatter:%s]: run_dn_scatter(plan=false) failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref(h_init.size()), h_got(h_init.size());
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got.data(), d_out_got, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [scatter:%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }

    double num = 0.0, den = 0.0;
    int nan_cnt = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        const float r = h_ref[kGuard + i];
        const float g = h_got[kGuard + i];
        if (!std::isfinite(g)) ++nan_cnt;
        const double d = static_cast<double>(g) - static_cast<double>(r);
        num += d * d;
        den += static_cast<double>(r) * static_cast<double>(r);
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    if (nan_cnt != 0 || !(rel_l2 < 1e-6)) {
        std::fprintf(stderr, "FAIL [scatter:%s]: rel_l2=%.3e nan=%d\n", label, rel_l2, nan_cnt);
        std::exit(1);
    }

    // Verify plan_groups=true path from fresh scratch produces identical accuracy.
    CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
    CK(cudaMemcpyAsync(d_out_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    if (!tc::run_dn_scatter(sc_args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [scatter:%s]: run_dn_scatter(plan=true) failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_got.data(), d_out_got, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [scatter:%s]: plan=true sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }
    num = 0.0;
    den = 0.0;
    nan_cnt = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        const float r = h_ref[kGuard + i];
        const float g = h_got[kGuard + i];
        if (!std::isfinite(g)) ++nan_cnt;
        const double d = static_cast<double>(g) - static_cast<double>(r);
        num += d * d;
        den += static_cast<double>(r) * static_cast<double>(r);
    }
    const double rel_l2_plan = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    if (nan_cnt != 0 || !(rel_l2_plan < 1e-6)) {
        std::fprintf(stderr, "FAIL [scatter:%s]: plan=true rel_l2=%.3e nan=%d\n", label, rel_l2_plan, nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] scatter:%-20s (n_embd=%d n_ff=%d rc=%d hot=%d sparse=%d) rel_l2=%.2e\n",
                label, n_embd, n_ff, rc, hot_tok_hits, static_cast<int>(sparse_aux), std::max(rel_l2, rel_l2_plan));

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_dx));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_csr_rw));
    CK(cudaFree(d_csr_ridx));
    CK(cudaFree(d_csr_toff));
    CK(cudaFree(d_csr_tids));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_gu_then_dn_scatter_e2e(int n_embd, int n_ff, float limit, const char* label) {
    const std::vector<int> cn_cases = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 64;
    const int acc_rows = static_cast<int>(q_rows);
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kIq3sBlkBytes;
    size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20261229u + static_cast<uint32_t>(n_embd) + static_cast<uint32_t>(n_ff));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_iq3s(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes + d_bytes) / kIq3sBlkBytes, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);

    std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    std::vector<int32_t> tok_ids(rc), place_ids(rc);
    std::vector<float> row_w(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    for (int i = 0; i < rc; ++i) {
        if (i == 0) tok_ids[i] = 0;
        else if (i % 5 == 0) tok_ids[i] = 3;  // hot token collision across experts
        else tok_ids[i] = td(rng);
        if (i == 0) row_w[i] = 0.0f;
        else if (i == 1) row_w[i] = -0.75f;
        else if (i == 2) row_w[i] = 1.25f;
        else row_w[i] = wd(rng);
    }

    std::vector<std::vector<int>> tok_rows(acc_rows);
    for (int i = 0; i < rc; ++i) tok_rows[tok_ids[i]].push_back(i);
    std::vector<int32_t> csr_tok_ids, csr_tok_off, csr_row_idx;
    std::vector<float> csr_row_w;
    int off = 0;
    for (int t = 0; t < acc_rows; ++t) {
        if (tok_rows[t].empty()) continue;
        csr_tok_ids.push_back(t);
        csr_tok_off.push_back(off);
        for (int r : tok_rows[t]) {
            csr_row_idx.push_back(r);
            csr_row_w.push_back(row_w[r]);
            ++off;
        }
    }
    csr_tok_off.push_back(off);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    std::uniform_real_distribution<float> init_d(-0.5f, 0.5f);
    std::vector<float> h_init(out_elems + 2 * kGuard, kSentinel);
    for (size_t i = 0; i < out_elems; ++i) h_init[kGuard + i] = init_d(rng);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
    float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_gu = nullptr, *d_dx = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_csr_tids, std::max<size_t>(1, csr_tok_ids.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_toff, csr_tok_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_ridx, std::max<size_t>(1, csr_row_idx.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_rw, std::max<size_t>(1, csr_row_w.size()) * sizeof(float)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMalloc(&d_dx, dx_bytes));
    CK(cudaMalloc(&d_out_ref, h_init.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_got, h_init.size() * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!csr_tok_ids.empty()) {
        CK(cudaMemcpy(d_csr_tids, csr_tok_ids.data(), csr_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_ridx, csr_row_idx.data(), csr_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_rw, csr_row_w.data(), csr_row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_csr_toff, csr_tok_off.data(), csr_tok_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));
    CK(cudaMemcpy(d_out_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_by_class(d_slots, d_slot_at, bounds, d_bounds, d_tok, d_place,
                     d_xq, q_rows, d_hq_ref, d_gu, d_dx,
                     gu_bytes, d_bytes, n_cached, rc, n_embd, n_ff, limit, stream);
    p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_out_ref + kGuard,
                      n_embd, static_cast<int>(csr_tok_ids.size()), rc, acc_rows, stream);

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.out = d_out_got + kGuard;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 2u * gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = kTypeIq3s;
    args.u_type = kTypeIq3s;
    args.d_type = kTypeIq3s;
    args.clamp_limit = limit;

    if (!tc::run_gu(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [%s]: run_gu(plan=true) failed\n", label);
        std::exit(1);
    }
    if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/false)) {
        std::fprintf(stderr, "FAIL [%s]: run_dn_scatter(plan=false) failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    std::vector<float> h_ref(h_init.size()), h_got(h_init.size());
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got.data(), d_out_got, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [%s]: hq mismatch (expected 0-ULP)\n", label);
        std::exit(1);
    }
    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }
    double num = 0.0, den = 0.0;
    int nan_cnt = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        const float r = h_ref[kGuard + i];
        const float g = h_got[kGuard + i];
        if (!std::isfinite(g)) ++nan_cnt;
        const double d = static_cast<double>(g) - static_cast<double>(r);
        num += d * d;
        den += static_cast<double>(r) * static_cast<double>(r);
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    if (nan_cnt != 0 || !(rel_l2 < 1e-6)) {
        std::fprintf(stderr, "FAIL [%s]: rel_l2=%.3e nan=%d\n", label, rel_l2, nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] %-28s (n_embd=%d n_ff=%d rc=%d) 0-ULP hq + rel_l2=%.2e\n",
                label, n_embd, n_ff, rc, rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_dx));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_csr_rw));
    CK(cudaFree(d_csr_ridx));
    CK(cudaFree(d_csr_toff));
    CK(cudaFree(d_csr_tids));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void run_bench() {
    constexpr int n_exp = 256;
    constexpr int n_tok = 1024;
    constexpr int n_used = 8;
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * (n_embd / 256) * kIq3sBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * kIq3sBlkBytes;
    const size_t slot_stride = 2u * gu_bytes + d_bytes;

    std::mt19937 rng(424242u);
    std::vector<double> probs(n_exp);
    for (int e = 0; e < n_exp; ++e) probs[e] = 1.0 / std::pow(static_cast<double>(e + 2), 0.9);
    std::discrete_distribution<int> pick(probs.begin(), probs.end());
    std::vector<std::vector<int32_t>> etoks(n_exp);
    std::vector<int> seen(n_exp, -1);
    for (int tok = 0; tok < n_tok; ++tok) {
        int picked = 0;
        while (picked < n_used) {
            const int e = pick(rng);
            if (seen[e] == tok) continue;
            seen[e] = tok;
            etoks[e].push_back(tok);
            ++picked;
        }
    }
    std::vector<int> order(n_exp);
    std::iota(order.begin(), order.end(), 0);
    auto tcls = [](size_t c) { return c <= 32 ? 0 : (c <= 128 ? 1 : 2); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return tcls(etoks[a].size()) < tcls(etoks[b].size());
    });

    std::vector<int32_t> bounds(n_exp + 1, 0), tok_ids, place_ids;
    std::vector<int64_t> slot_at(n_exp);
    int cls_cnt[3] = {};
    for (int g = 0; g < n_exp; ++g) {
        const auto& tv = etoks[order[g]];
        bounds[g + 1] = bounds[g] + static_cast<int32_t>(tv.size());
        slot_at[g] = static_cast<int64_t>(order[g]) * static_cast<int64_t>(slot_stride);
        if (!tv.empty()) ++cls_cnt[tcls(tv.size())];
        for (int32_t tok : tv) tok_ids.push_back(tok);
    }
    const int rc = bounds.back();
    place_ids.resize(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    std::shuffle(place_ids.begin(), place_ids.end(), rng);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_exp) * slot_stride);
    fill_iq3s(h_slots.data(), h_slots.size() / kIq3sBlkBytes, rng);
    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, n_tok, n_embd, rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (n_ff + (n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * 2u * n_ff * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rc) * n_embd * sizeof(float);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    float *d_gu = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq, hq_bytes));
    CK(cudaMalloc(&d_gu, gu_tmp_bytes));
    CK(cudaMalloc(&d_out, out_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.place_ids = d_place;
    args.xq = d_xq;
    args.hq = d_hq;
    args.out = d_out;
    args.scratch = d_gu;
    args.scratch_bytes = gu_tmp_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 2u * gu_bytes;
    args.n_cached = n_exp;
    args.rc = rc;
    args.q_rows = n_tok;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = kTypeIq3s;
    args.u_type = kTypeIq3s;
    args.d_type = kTypeIq3s;
    args.clamp_limit = 7.0f;

    auto bench_fn = [&](auto&& fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) fn();
        CK(cudaStreamSynchronize(stream));
        std::vector<float> us(iters);
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int i = 0; i < iters; ++i) {
            CK(cudaEventRecord(e0, stream));
            fn();
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us[i] = ms * 1000.0f;
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        std::sort(us.begin(), us.end());
        return us[iters / 2];
    };

    const float ref_us = bench_fn([&] {
        run_ref_by_class(d_slots, d_slot_at, bounds, d_bounds, d_tok, d_place,
                         d_xq, n_tok, d_hq, d_gu, d_out,
                         gu_bytes, d_bytes, n_exp, rc, n_embd, n_ff, 7.0f, stream);
    }, 5, 20);

    const float tc_us = bench_fn([&] {
        if (!tc::run(args, stream)) std::exit(1);
    }, 5, 20);

    std::printf("[BENCH] E=%d n_tok=%d rc=%d zipf(<=32:%d 33..128:%d >128:%d) ref_i8m=%.1f us | moe_iq3s_tc=%.1f us | speedup=%.2fx\n",
                n_exp, n_tok, rc, cls_cnt[0], cls_cnt[1], cls_cnt[2], ref_us, tc_us, ref_us / tc_us);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void run_bench_scatter() {
    constexpr int n_exp = 256;
    constexpr int n_used = 8;
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    size_t vram_free = 0, vram_total = 0;
    const bool have_mem = (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess);
    if (!have_mem) (void)cudaGetLastError();
    const int n_tok = (have_mem && vram_free >= (size_t(1536) << 20)) ? 4096 : 1024;
    const size_t d_bytes = static_cast<size_t>(n_embd) * (n_ff / 256) * kIq3sBlkBytes;

    std::mt19937 rng(424243u);
    std::vector<double> probs(n_exp);
    for (int e = 0; e < n_exp; ++e) probs[e] = 1.0 / std::pow(static_cast<double>(e + 2), 0.9);
    std::discrete_distribution<int> pick(probs.begin(), probs.end());
    std::vector<std::vector<int32_t>> etoks(n_exp);
    std::vector<int> seen(n_exp, -1);
    for (int tok = 0; tok < n_tok; ++tok) {
        int picked = 0;
        while (picked < n_used) {
            const int e = pick(rng);
            if (seen[e] == tok) continue;
            seen[e] = tok;
            etoks[e].push_back(tok);
            ++picked;
        }
    }
    std::vector<int32_t> bounds(n_exp + 1, 0), tok_ids, place_ids;
    std::vector<int64_t> slot_at(n_exp);
    for (int g = 0; g < n_exp; ++g) {
        bounds[g + 1] = bounds[g] + static_cast<int32_t>(etoks[g].size());
        slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(d_bytes);
        for (int32_t tok : etoks[g]) tok_ids.push_back(tok);
    }
    const int rc = bounds.back();
    place_ids.resize(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    std::uniform_real_distribution<float> wd(0.05f, 0.25f);
    std::vector<float> row_w(rc);
    std::vector<std::vector<int>> tok_rows(n_tok);
    for (int i = 0; i < rc; ++i) {
        row_w[i] = wd(rng);
        tok_rows[tok_ids[i]].push_back(i);
    }
    std::vector<int32_t> csr_tids, csr_toff, csr_ridx;
    std::vector<float> csr_rw;
    int off = 0;
    for (int t = 0; t < n_tok; ++t) {
        if (tok_rows[t].empty()) continue;
        csr_tids.push_back(t);
        csr_toff.push_back(off);
        for (int r : tok_rows[t]) {
            csr_ridx.push_back(r);
            csr_rw.push_back(row_w[r]);
            ++off;
        }
    }
    csr_toff.push_back(off);

    std::vector<uint8_t> h_dn(static_cast<size_t>(n_exp) * d_bytes);
    fill_iq3s(h_dn.data(), h_dn.size() / kIq3sBlkBytes, rng);
    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng);

    const size_t dx_bytes = static_cast<size_t>(rc) * n_embd * sizeof(float);
    const size_t fo_bytes = static_cast<size_t>(n_tok) * n_embd * sizeof(float);
    const size_t scratch_bytes = tc::required_scratch_bytes(n_exp, rc);

    uint8_t *d_dn = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
    float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_dx = nullptr, *d_fo = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;

    auto cleanup = [&]() {
        tc::set_override(-1);
        if (e1) (void)cudaEventDestroy(e1);
        if (e0) (void)cudaEventDestroy(e0);
        if (stream) (void)cudaStreamDestroy(stream);
        if (d_fo) (void)cudaFree(d_fo);
        if (d_dx) (void)cudaFree(d_dx);
        if (d_scratch) (void)cudaFree(d_scratch);
        if (d_hq) (void)cudaFree(d_hq);
        if (d_csr_rw) (void)cudaFree(d_csr_rw);
        if (d_csr_ridx) (void)cudaFree(d_csr_ridx);
        if (d_csr_toff) (void)cudaFree(d_csr_toff);
        if (d_csr_tids) (void)cudaFree(d_csr_tids);
        if (d_row_w) (void)cudaFree(d_row_w);
        if (d_place) (void)cudaFree(d_place);
        if (d_tok) (void)cudaFree(d_tok);
        if (d_bounds) (void)cudaFree(d_bounds);
        if (d_slot_at) (void)cudaFree(d_slot_at);
        if (d_dn) (void)cudaFree(d_dn);
    };
    auto fail_ck = [&](cudaError_t err, int line) {
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, line, cudaGetErrorString(err));
        cleanup();
        std::exit(1);
    };
#define CK_S(x)                                                                                    \
    do {                                                                                           \
        cudaError_t err__ = (x);                                                                   \
        if (err__ != cudaSuccess) fail_ck(err__, __LINE__);                                        \
    } while (0)

    CK_S(cudaMalloc(&d_dn, h_dn.size()));
    CK_S(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK_S(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK_S(cudaMalloc(&d_csr_tids, csr_tids.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_csr_toff, csr_toff.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_csr_ridx, csr_ridx.size() * sizeof(int32_t)));
    CK_S(cudaMalloc(&d_csr_rw, csr_rw.size() * sizeof(float)));
    CK_S(cudaMalloc(&d_hq, h_hq.size()));
    CK_S(cudaMalloc(&d_scratch, scratch_bytes));
    CK_S(cudaMalloc(&d_dx, dx_bytes));
    CK_S(cudaMalloc(&d_fo, fo_bytes));

    CK_S(cudaMemcpy(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_csr_tids, csr_tids.data(), csr_tids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_csr_toff, csr_toff.data(), csr_toff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_csr_ridx, csr_ridx.data(), csr_ridx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_csr_rw, csr_rw.data(), csr_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_S(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));

    CK_S(cudaStreamCreate(&stream));
    tc::set_override(1);

    tc::Args args{};
    args.slot0 = d_dn;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.place_ids = d_place;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.hq = d_hq;
    args.out = d_dx;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 0;
    args.n_cached = n_exp;
    args.rc = rc;
    args.acc_rows = n_tok;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.d_type = kTypeIq3s;

    if (!tc::run_dn(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [bench_scatter]: initial run_dn failed\n");
        cleanup();
        std::exit(1);
    }
    CK_S(cudaStreamSynchronize(stream));

    CK_S(cudaEventCreate(&e0));
    CK_S(cudaEventCreate(&e1));

    auto bench_fn = [&](auto&& fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) {
            CK_S(cudaMemsetAsync(d_fo, 0, fo_bytes, stream));
            fn();
        }
        CK_S(cudaStreamSynchronize(stream));
        std::vector<float> us(iters);
        for (int i = 0; i < iters; ++i) {
            CK_S(cudaMemsetAsync(d_fo, 0, fo_bytes, stream));
            CK_S(cudaEventRecord(e0, stream));
            fn();
            CK_S(cudaEventRecord(e1, stream));
            CK_S(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK_S(cudaEventElapsedTime(&ms, e0, e1));
            us[i] = ms * 1000.0f;
        }
        std::sort(us.begin(), us.end());
        return us[iters / 2];
    };

    const float split_us = bench_fn([&] {
        tc::Args a = args;
        a.out = d_dx;
        if (!tc::run_dn(a, stream, /*plan_groups=*/false)) {
            std::fprintf(stderr, "FAIL [bench_scatter]: run_dn failed\n");
            cleanup();
            std::exit(1);
        }
        p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_fo,
                          n_embd, static_cast<int>(csr_tids.size()), rc, n_tok, stream);
    }, 5, 20);

    const float scatter_us = bench_fn([&] {
        tc::Args a = args;
        a.place_ids = nullptr;
        a.out = d_fo;
        if (!tc::run_dn_scatter(a, stream, /*plan_groups=*/false)) {
            std::fprintf(stderr, "FAIL [bench_scatter]: run_dn_scatter failed\n");
            cleanup();
            std::exit(1);
        }
    }, 5, 20);

    std::printf("[BENCH] scatter E=%d n_tok=%d rc=%d dn+gather_add=%.1f us | dn_scatter=%.1f us | speedup=%.2fx\n",
                n_exp, n_tok, rc, split_us, scatter_us, split_us / scatter_us);

#undef CK_S
    cleanup();
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else {
            std::fprintf(stderr, "Usage: %s [--bench]\n", argv[0]);
            return 2;
        }
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA GPU\n");
        return 77;
    }
    if (!tc::device_supported()) {
        std::printf("SKIP: CUDA device < SM80\n");
        return 77;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_enabled_precedence();
    test_negative_guards();
    test_parity_shape(2048, 512, 7.0f, "qwen4_lim7");
    test_parity_shape(2048, 512, std::numeric_limits<float>::infinity(), "qwen4_inf");
    test_parity_shape(512, 256, 7.0f, "general_512x256_lim7");
    test_parity_shape(256, 768, 7.0f, "general_256x768_lim7");
    test_parity_independent_gu(2048, 512, 7.0f, "indep_gu_qwen4_dt18");
    test_parity_independent_dn(2048, 512, "indep_dn_qwen4_gt18");
    test_parity_independent_dn(512, 256, "indep_dn_512x256_gt18");
    {
        std::vector<int> cn_260(260, 0);
        cn_260[0] = 1;
        cn_260[127] = 65;
        cn_260[255] = 7;
        cn_260[256] = 1;
        cn_260[257] = 64;
        cn_260[258] = 0;
        cn_260[259] = 33;
        test_parity_shape(512, 256, 7.0f, "multi_iter_260", cn_260);
        test_dn_scatter_case(2048, 512, {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0},
                             false, "qwen4_lim7");
        test_dn_scatter_case(512, 256, {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0},
                             false, "general_512x256_lim7");
        test_dn_scatter_case(256, 768, {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0},
                             false, "general_256x768_lim7");
        test_dn_scatter_case(2048, 512, {0, 3, 17, 64, 65, 9, 128, 0},
                             true, "staged_agg_qwen4_lim7");
        test_dn_scatter_case(512, 256, cn_260, false, "multi_iter_260");
        test_gu_then_dn_scatter_e2e(2048, 512, 7.0f, "e2e_gu_dn_scatter_qwen4_lim7");
    }
    tc::set_override(-1);
    if (do_bench) {
        run_bench();
        run_bench_scatter();
    }
    tc::set_override(-1);

    std::printf("ALL PASS\n");
    return 0;
}
